// SPDX-License-Identifier: Apache-2.0
// One caller, one stream, one pinned mailbox. All three indices are needed:
// input token, logical expert, and the original post-topk output position.
#include "cpu/cpu.h"
#include "feedback.cuh"

#include <memory>

namespace {
struct Mailbox {
    int jobs;
    adaptive::Sample sample;
    int2 routes[adaptive::routes_max];
    alignas(16) half x[adaptive::routes_max][2048], y[adaptive::routes_max][2048];
};

__global__ void make_silu_table(half2* lut) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    using Pair = vllm::PackedTypeConverter<c10::Half>::Type;
    Pair bits = __halves2half2(__ushort_as_half(2*i), __ushort_as_half(2*i+1));
    lut[i] = vllm::packed_silu_kernel<Pair>(bits, 1.0f);
}

// Default mixed batches use only cold singletons. Decode and wide batches use splitcost.
__global__ void select_misses(int* ids, int n, const int* owner, int slots,
                              int limit, int2* list, Mailbox* box, int* cpu_groups, int* counters, const float* heat, int batch) {
    __shared__ int count[128], take[128];
    int i = threadIdx.x;
    if (i < 128) {
        count[i] = 0;
        take[i] = 1;
    }
    __syncthreads();
    if (i < slots && owner[i] >= 0) take[owner[i]] = 0;
    int e = i < n ? ids[i] : 0;
    if (i < n) atomicAdd(count + e, 1);
    __syncthreads();
    int holes = __syncthreads_count(i < slots && owner[i] < 0);
    if (i < 128) {
        float hot = 0;
        if (!holes && take[i] && count[i] == 1) {
            for (int j=0; j<batch; ++j) hot = __fadd_rn(hot, heat[j*128+i]);
        }
        take[i] = !holes && take[i] && count[i] == 1 && hot <= 1.5f;
    }
    __syncthreads();
    if (!i) {
        for (int j = 0; j < 128; ++j) {
            take[j] = take[j] && count[j] && count[j] <= limit;
            if (take[j]) limit -= count[j];
        }
    }
    __syncthreads();
    const int groups = __syncthreads_count(i < 128 && take[i]);
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage scratch;
    int rank, total;
    Scan(scratch).ExclusiveSum(int(i < n && take[e]), rank, total);
    if (!i) {
        list[0] = make_int2(total, 0);
        box->jobs = total;
        *cpu_groups = groups;
        counters[0] += total;
        counters[1] += groups;
        counters[2]++;
        if (total) counters[3]++;
    }
    if (i < n && take[e]) {
        list[rank + 1] = box->routes[rank] = make_int2(i, e);
        ids[i] = experts; // count_tiles ignores the padding bin.
    }
}

__global__ void gather_inputs(const int4* x, const int2* list, Mailbox* box, int4* gate) {
    for (int j = blockIdx.x; j < list[0].x; j += gridDim.x) {
        int pos = list[j+1].x;
        // The shared SiLU launch covers all route positions. Do not read
        // an uninitialized W13 output at positions skipped by the GPU.
        if (threadIdx.x < 192) gate[192 * pos + threadIdx.x] = make_int4(0, 0, 0, 0);
        int token = pos / 8;
        reinterpret_cast<int4*>(box->x[j])[threadIdx.x] = x[token * 256 + threadIdx.x];
    }
}

__global__ void restore_routes(half* output, const float* weights, const int2* list, const Mailbox* box) {
    int j = blockIdx.x, pos = list[j+1].x;
    half w = __float2half_rn(weights[pos]);
    for (int i = threadIdx.x; i < 2048; i += blockDim.x)
        output[pos * 2048 + i] = __hmul(box->y[j][i], w);
}

struct CpuBridge {
    adaptive::Tracker tracker;
    void* pool = nullptr;
    Mailbox *host = nullptr, *device = nullptr;
    int gpu = -1;
    cudaStream_t stream{};
    ~CpuBridge() {
        if (host) cudaStreamSynchronize(stream);
        ht_destroy(pool);
        if (host) cudaFreeHost(host);
    }

    void init(int first, int sibling) {
        tracker.init();
        stream = get_current_cuda_stream();
        cuda_check(cudaGetDevice(&gpu));
        cuda_check(cudaHostAlloc(&host, sizeof(Mailbox), cudaHostAllocMapped));
        cuda_check(cudaHostGetDevicePointer(&device, host, 0));
        make_silu_table<<<128,256,0,stream>>>(reinterpret_cast<half2*>(device->y));
        cuda_check(cudaGetLastError());
        cuda_check(cudaStreamSynchronize(stream));
        pool = ht_create(first, sibling, host->y);
        STD_TORCH_CHECK(pool, "CPU worker affinity must match the requested 32 physical cores");
    }
};

thread_local std::unique_ptr<CpuBridge> cpu;

void cpu_open(const TorchTensor& x, int64_t first, int64_t sibling) {
    DeviceGuard guard(x.get_device_index());
    STD_TORCH_CHECK(!cpu && first >= 0 && first < 1024 && sibling >= 0 && sibling < 1024,
                    "Invalid or duplicate CPU pool");
    auto fresh = std::make_unique<CpuBridge>();
    fresh->init(first, sibling);
    cpu = std::move(fresh);
}

void cpu_close(const TorchTensor& x) {
    DeviceGuard guard(x.get_device_index());
    STD_TORCH_CHECK(cpu && cpu->gpu == x.get_device_index(), "No active pool for this GPU");
    cpu.reset();
    if (ready::context && ready::context->gpu == x.get_device_index()) {
        ready::context.reset();
    }
}

// Host-only snapshot. A completed last span can be observed without a new fence.
void split_feedback(const TorchTensor& anchor, const TorchTensor& stats) {
    DeviceGuard guard(anchor.get_device_index());
    STD_TORCH_CHECK(cpu && cpu->gpu == anchor.get_device_index() && stats.device().is_cpu(),
                    "Expected active CPU workers and CPU statistics buffer");
    check(stats, stats, ScalarType::Float, {3});
    auto& t=cpu->tracker;
    t.collect(t.spans[t.next^1]);
    float* out=stats.mutable_data_ptr<float>();
    out[0]=t.gain.cpu;
    out[1]=t.gain.compute;
    out[2]=t.gain.mapped;
}

struct Split {
    const TorchTensor &packed, &entries;
    int64_t limit;
    bool wide;
    void validate(const TorchTensor& x) const {
        STD_TORCH_CHECK(cpu && cpu->gpu == x.get_device_index() &&
                        cpu->stream == get_current_cuda_stream(), "CPU pool device or stream mismatch");
        STD_TORCH_CHECK(x.size(0) <= (wide ? ht_max_rows : 32) && limit >= 0 && limit <= adaptive::routes_max, "CPU decode shape");
        STD_TORCH_CHECK(packed.device().is_cpu(), "CPU tensors required");
        check(packed, packed, ScalarType::Byte, {128, static_cast<int64_t>(ht_bytes())});
        check(entries, x, ScalarType::Half, {x.size(0) * 8, 2048});
    }

    void submit(const TorchTensor& x, int* ids, const int* owners, int slots, int2* list, int4* gate, int* cpu_groups, int* counters, const float* heat, int batch) const {
        auto& c = *cpu;
        select_misses<<<1,256,0,c.stream>>>(ids, x.size(0)*8, owners, slots,
            limit, list, c.device, cpu_groups, counters, heat, batch);
        cuda_check(cudaGetLastError());
        gather_inputs<<<limit ? limit : 1,256,0,c.stream>>>(static_cast<const int4*>(x.const_data_ptr()), list, c.device, gate);
        cuda_check(cudaGetLastError());
    }

    void finish(const float* weights, const int2* list, bool decode) const {
        // Ticket::submit already waited for both the mailbox and the DMA plan.
        auto& c = *cpu;
        int n = c.host->jobs;
        STD_TORCH_CHECK(n >= 0 && n <= limit, "Invalid CPU job count");
        const void* rows[adaptive::routes_max];
        for (int j = 0; j < n; ++j) {
            int e = c.host->routes[j].y;
            STD_TORCH_CHECK(e >= 0 && e < 128, "Invalid CPU expert");
            rows[j] = packed.const_data_ptr<uint8_t>() + size_t(e)*ht_bytes();
        }
        using Clock=std::chrono::steady_clock;
        const bool timing=decode && n;
        const auto begin=timing?Clock::now():Clock::time_point{};
        if (n) STD_TORCH_CHECK(ht_run(c.pool, n, rows, c.host->x, c.host->y) == 0, "CPU expert failure");
        const float us=timing?std::chrono::duration<float,std::micro>(Clock::now()-begin).count():0.f;
        if (n) {
            restore_routes<<<n,256,0,c.stream>>>(static_cast<half*>(entries.mutable_data_ptr()), weights, list, c.device);
            cuda_check(cudaGetLastError());
        }
        if (decode) c.tracker.finish(c.host->sample,n,us);
    }
};
} // namespace
