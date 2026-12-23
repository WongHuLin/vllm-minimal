// SPDX-License-Identifier: Apache-2.0
// One caller, one stream, one pinned mailbox. All three indices are needed:
// input token, logical expert, and the original post-topk output position.
#include "cpu/cpu.h"
#include <chrono>
#include <memory>

namespace {
struct Mailbox {
    int jobs;
    int2 routes[128];
    alignas(16) half x[128][2048], y[128][2048];
    int estimate[4];
};

__global__ void make_silu_table(half2* lut) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    using Pair = vllm::PackedTypeConverter<c10::Half>::Type;
    Pair bits = __halves2half2(__ushort_as_half(2*i), __ushort_as_half(2*i+1));
    lut[i] = vllm::packed_silu_kernel<Pair>(bits, 1.0f);
}

// The caller supplies eligible IDs. Reserve only complete missing experts,
// never a prefix of a repeated expert. Remaining jobs take the V3 GPU path.
__global__ void select_misses(int* ids, int n, const int* owner, int slots, const int* allow,
                              int limit, int2* list, Mailbox* box, int* miss, int* counters, const float* heat, int batch) {
    __shared__ int count[128], take[128];
    int i = threadIdx.x;
    if (i < 128) {
        count[i] = 0;
        take[i] = allow[i];
    }
    __syncthreads();
    if (i < slots && owner[i] >= 0) take[owner[i]] = 0;
    int e = i < n ? ids[i] : 0;
    if (i < n) atomicAdd(count + e, 1);
    __syncthreads();
    int holes = __syncthreads_count(i < slots && owner[i] < 0);
    if (heat && i < 128) {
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
        if (miss) {
            *miss = groups;
            counters[0] += total;
            counters[1] += groups;
            counters[2]++;
            if (total) counters[3]++;
        }
    }
    if (i < n && take[e]) {
        list[rank + 1] = box->routes[rank] = make_int2(i, e);
        ids[i] = experts; // count_tiles ignores the padding bin.
    }
}

__global__ void gather_inputs(const int4* x, const int2* list, Mailbox* box, int4* gate) {
    int j = blockIdx.x;
    if (j < list[0].x) {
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
    void* pool = nullptr;
    Mailbox *host = nullptr, *device = nullptr;
    int gpu = -1;
    cudaStream_t stream{};
    cudaEvent_t ready{}, start{}, returned{}, joined{};
    ~CpuBridge() {
        if (host) cudaStreamSynchronize(stream);
        ht_destroy(pool);
        for (auto e : {ready, start, returned, joined}) if (e) cudaEventDestroy(e);
        if (host) cudaFreeHost(host);
    }

    void init(int first, int sibling) {
        stream = get_current_cuda_stream();
        cuda_check(cudaGetDevice(&gpu));
        cuda_check(cudaHostAlloc(&host, sizeof(Mailbox), cudaHostAllocMapped));
        cuda_check(cudaHostGetDevicePointer(&device, host, 0));
        for (auto p : {&ready, &start, &returned, &joined}) cuda_check(cudaEventCreate(p));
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
}

struct Split {
    const TorchTensor &packed, &allow, &entries, &stats;
    int64_t limit;
    bool profile;
    void validate(const TorchTensor& x) const {
        STD_TORCH_CHECK(cpu && cpu->gpu == x.get_device_index() &&
                        cpu->stream == get_current_cuda_stream(), "CPU pool device or stream mismatch");
        STD_TORCH_CHECK(x.size(0) <= 32 && limit >= 0 && limit <= 128, "CPU decode shape");
        STD_TORCH_CHECK(packed.device().is_cpu() && stats.device().is_cpu(), "CPU tensors required");
        check(packed, packed, ScalarType::Byte, {128, static_cast<int64_t>(ht_bytes())});
        check(allow, x, ScalarType::Int, {128});
        check(entries, x, ScalarType::Half, {x.size(0) * 8, 2048});
        check(stats, stats, ScalarType::Float, {4});
    }

    void submit(const TorchTensor& x, int* ids, const int* owners, int slots, int2* list, int4* gate, int* miss, int* counters, const float* heat, int batch) const {
        auto& c = *cpu;
        if (profile) cuda_check(cudaEventRecord(c.start, c.stream));
        select_misses<<<1,256,0,c.stream>>>(ids, x.size(0)*8, owners, slots,
            allow.const_data_ptr<int>(), limit, list, c.device, miss, counters, heat, batch);
        cuda_check(cudaGetLastError());
        gather_inputs<<<limit ? limit : 1,256,0,c.stream>>>(static_cast<const int4*>(x.const_data_ptr()), list, c.device, gate);
        cuda_check(cudaGetLastError());
        cuda_check(cudaEventRecord(c.ready, c.stream));
    }

    void finish(const float* weights, const int2* list, bool waited=false, long long* extended=nullptr, bool dynamic=false) const {
        auto& c = *cpu;
        // Resident GPU computation is already queued. The ready event also
        // fences the previous call's use of this stream-local mailbox.
        if (!waited) cuda_check(cudaEventSynchronize(c.ready));
        int n = c.host->jobs;
        STD_TORCH_CHECK(n >= 0 && n <= limit, "Invalid CPU job count");
        const void* rows[128];
        for (int j = 0; j < n; ++j) {
            int e = c.host->routes[j].y;
            STD_TORCH_CHECK(e >= 0 && e < 128, "Invalid CPU expert");
            rows[j] = packed.const_data_ptr<uint8_t>() + size_t(e)*ht_bytes();
        }
        auto begin = std::chrono::steady_clock::now();
        if (n) STD_TORCH_CHECK(ht_run(c.pool, n, rows, c.host->x, c.host->y) == 0, "CPU expert failure");
        auto stop=std::chrono::steady_clock::now();
        if (extended) {
            unsigned used[4]={};
            for(int j=0;j<n;++j) {
                int e=c.host->routes[j].y;
                used[e/32]|=1u<<(e%32);
            }
            extended[0]=n;
            extended[1]=__builtin_popcount(used[0])+__builtin_popcount(used[1])+
                        __builtin_popcount(used[2])+__builtin_popcount(used[3]);
            extended[3]=n?std::chrono::duration_cast<std::chrono::nanoseconds>(stop-begin).count():0;
            extended[7]=n?std::chrono::duration_cast<std::chrono::nanoseconds>(stop.time_since_epoch()).count():0;
            if(dynamic) {
                extended[2]=1000ll*c.host->estimate[0];
                for(int j=1;j<4;j++) extended[3+j]=1000ll*c.host->estimate[j];
            }
        }
        float* values = stats.mutable_data_ptr<float>();
        values[0] = n;
        values[1] = std::chrono::duration<float, std::micro>(stop-begin).count();
        values[2] = values[3] = 0;
        if (profile) cuda_check(cudaEventRecord(c.returned, c.stream));
        if (n) {
            restore_routes<<<n,256,0,c.stream>>>(static_cast<half*>(entries.mutable_data_ptr()), weights, list, c.device);
            cuda_check(cudaGetLastError());
        }
        if (profile) {
            cuda_check(cudaEventRecord(c.joined, c.stream));
            cuda_check(cudaEventSynchronize(c.joined));
            cuda_check(cudaEventElapsedTime(values+2, c.start, c.ready));
            cuda_check(cudaEventElapsedTime(values+3, c.returned, c.joined));
            values[2] *= 1000;
            values[3] *= 1000;
        }
    }
};
} // namespace
