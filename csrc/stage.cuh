// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda.h>
#include <cstdint>
#include <memory>

namespace ready {
constexpr int unit_bytes = 768 * 1024;
constexpr int flag_bytes = 2 * experts * sizeof(unsigned);

struct Resources {
    int gpu = -1;
    cudaStream_t stream = nullptr, demand = nullptr, refill = nullptr;
    cudaEvent_t planned = nullptr, joined = nullptr;
    unsigned* flags = nullptr;
    unsigned epoch = 0;
    Packet *host = nullptr, *device = nullptr;

    // A sweep owns distinct state rows and weight units until its final join.
    const int* scope = nullptr;
    int pitch = 0;
    uint64_t seen = 0;
    bool pending = false;

    void initialize(int id, cudaStream_t current) {
        stream = current;
        gpu = id;
        for (auto s : {&demand, &refill}) cuda_check(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
        for (auto e : {&planned, &joined}) cuda_check(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        cuda_check(cudaHostAlloc(&host, sizeof(Packet), cudaHostAllocMapped));
        for (int i = 0; i < experts; ++i) host->ids[i] = i;
        cuda_check(cudaHostGetDevicePointer(&device, host, 0));
        cuda_check(cudaMalloc(&flags, flag_bytes));
        cuda_check(cudaMemsetAsync(flags, 0, flag_bytes, stream));
    }

    ~Resources() {
        for (auto s : {demand, refill}) if (s) { cudaStreamSynchronize(s); cudaStreamDestroy(s); }
        for (auto e : {planned, joined}) if (e) cudaEventDestroy(e);
        if (host) cudaFreeHost(host);
        if (flags) cudaFree(flags);
    }

    void visit(const int* row, int stride, int layer) {
        uint64_t bit = 1ULL << layer;
        STD_TORCH_CHECK(stride == pitch && row == scope + 2 * pitch * layer && !(seen & bit),
                        "Unexpected or repeated layer in refill scope");
        seen |= bit;
    }

    // Waits capture the current recording, so both copy streams can reuse this event.
    void join(cudaStream_t producer) {
        auto status = cudaEventRecord(joined, producer);
        if (status == cudaSuccess) status = cudaStreamWaitEvent(stream, joined);
        if (status != cudaSuccess) cudaStreamSynchronize(producer);
        cuda_check(status);
    }
};

thread_local std::unique_ptr<Resources> context;

inline Resources& resources(int gpu, cudaStream_t stream) {
    if (context && (context->gpu != gpu || context->stream != stream)) {
        STD_TORCH_CHECK(!context->scope, "Cannot change streams inside a refill scope");
        DeviceGuard old_device(context->gpu);
        context.reset();
    }
    if (!context) {
        auto p = std::make_unique<Resources>();
        p->initialize(gpu, stream);
        context = std::move(p);
    }
    auto& r = *context;
    if (++r.epoch == 0) {
        cuda_check(cudaMemsetAsync(r.flags, 0, flag_bytes, stream));
        ++r.epoch;
    }
    return r;
}

void refill_scope(const TorchTensor& state, bool begin) {
    auto gpu = state.get_device_index();
    DeviceGuard guard(gpu);
    auto stream = get_current_cuda_stream();
    STD_TORCH_CHECK(state.dim() == 3 && state.size(2) > 0 && state.size(2) <= experts,
                    "Invalid refill scope state");
    check(state, state, ScalarType::Int, {48, 2, state.size(2)});
    auto base = state.const_data_ptr<int>();
    if (begin) {
        STD_TORCH_CHECK(!context || !context->scope, "Nested refill scope");
        auto& r = resources(gpu, stream);
        r.scope = base;
        r.pitch = state.size(2);
        r.seen = 0;
    } else {
        STD_TORCH_CHECK(context && context->scope == base && context->gpu == gpu &&
                        context->stream == stream, "Mismatched refill scope");
        context->scope = nullptr;
        if (context->pending) {
            context->pending = false;
            context->join(context->refill);
        }
    }
}

// Projection layout: two possibly disjoint W13 units, followed by one W2 unit.
inline void copy_projection(cudaStream_t stream, void* bank, int units, int4 job,
                            const void* weights, bool down) {
    auto [tag, lo, hi, out] = job;
    auto valid = [units](int unit) { return unit >= 0 && unit < units; };
    STD_TORCH_CHECK(down ? valid(out) : valid(lo) && valid(hi), "DMA unit out of range");
    auto src = static_cast<const char*>(weights) + size_t(tag % experts) * (down ? 1 : 2) * unit_bytes;
    auto copy = [&](int unit, int offset = 0, int count = 1) {
        auto dst = static_cast<char*>(bank) + size_t(unit) * unit_bytes;
        cuda_check(cudaMemcpyAsync(dst, src + offset * unit_bytes, count * unit_bytes, cudaMemcpyHostToDevice, stream));
    };
    if (down) copy(out);
    else if (hi == lo + 1) copy(lo, 0, 2);
    else {
        copy(lo);
        copy(hi, 1);
    }
}

struct Ticket {
    Resources* r;
    int* state;
    int slots;
    bool committed = false;

    ~Ticket() {
        // Foreground owners were assigned by the router before DMA submission.
        if (!r || committed) return;
        cudaStreamSynchronize(r->demand);
        cudaStreamSynchronize(r->stream);
        cudaMemsetAsync(state, 0xff, slots * sizeof(int), r->stream);
        cudaStreamSynchronize(r->stream);
    }

    // Demand publishes each projection to the waiting GEMM. Background
    // copies publish the owner only after W2, using H2D for VMM-backed state.
    void publish(cudaStream_t stream, bool down, int tag) {
        int id = tag % experts;
        if (stream == r->demand) {
            auto flag = reinterpret_cast<CUdeviceptr>(r->flags + down * experts + id);
            STD_TORCH_CHECK(cuStreamWriteValue32(stream, flag, r->epoch, CU_STREAM_WRITE_VALUE_DEFAULT)
                            == CUDA_SUCCESS, "DMA release failed");
        } else if (down) {
            cuda_check(cudaMemcpyAsync(state + tag / experts, r->host->ids + id, sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
        }
    }

    void submit(const void* w13, const void* w2, void* bank, int units) {
        cuda_check(cudaEventSynchronize(r->planned));
        const Packet& p = *r->host;
        STD_TORCH_CHECK(0 <= p.hits && p.hits <= p.active && p.active <= slots &&
                        p.extra >= 0 && p.extra <= slots - p.active, "Malformed DMA plan");

        // Both paths enqueue all W13 jobs first, then all W2 jobs.
        auto upload = [&](int begin, int end, cudaStream_t stream) {
            for (bool down : {false, true}) {
                for (int i = begin; i < end; ++i) {
                    int4 job = p.jobs[i];
                    STD_TORCH_CHECK(unsigned(job.x) < unsigned(slots * experts), "DMA slot out of range");
                    copy_projection(stream, bank, units, job, down ? w2 : w13, down);
                    publish(stream, down, job.x);
                }
            }
        };

        if (p.hits < p.active) {
            upload(p.hits, p.active, r->demand);
            r->join(r->demand);
        }
        committed = true;
        if (!p.extra) return;
        try {
            upload(p.active, p.active + p.extra, r->refill);
            if (r->scope) r->pending = true;
            else r->join(r->refill);
        } catch (...) {
            // No partially written pair can become valid or race a new KV loan.
            cudaStreamSynchronize(r->refill);
            throw;
        }
    }
};
} // namespace ready
