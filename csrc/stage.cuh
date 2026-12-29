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
    cudaStream_t stream = nullptr, demand = nullptr;
    cudaEvent_t planned = nullptr, joined = nullptr;
    unsigned* flags = nullptr;
    unsigned epoch = 0;
    Packet *host = nullptr, *device = nullptr;

    void initialize(int id, cudaStream_t current) {
        stream = current;
        gpu = id;
        cuda_check(cudaStreamCreateWithFlags(&demand, cudaStreamNonBlocking));
        for (auto e : {&planned, &joined}) cuda_check(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        cuda_check(cudaHostAlloc(&host, sizeof(Packet), cudaHostAllocMapped));
        cuda_check(cudaHostGetDevicePointer(&device, host, 0));
        cuda_check(cudaMalloc(&flags, flag_bytes));
        cuda_check(cudaMemsetAsync(flags, 0, flag_bytes, stream));
    }

    ~Resources() {
        if (demand) { cudaStreamSynchronize(demand); cudaStreamDestroy(demand); }
        for (auto e : {planned, joined}) if (e) cudaEventDestroy(e);
        if (host) cudaFreeHost(host);
        if (flags) cudaFree(flags);
    }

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

    void publish(cudaStream_t stream, bool down, int tag) {
        int id = tag % experts;
        auto flag = reinterpret_cast<CUdeviceptr>(r->flags + down * experts + id);
        STD_TORCH_CHECK(cuStreamWriteValue32(stream, flag, r->epoch, CU_STREAM_WRITE_VALUE_DEFAULT)
                        == CUDA_SUCCESS, "DMA release failed");
    }

    void submit(const void* w13, const void* w2, void* bank, int units) {
        cuda_check(cudaEventSynchronize(r->planned));
        const Packet& p = *r->host;
        STD_TORCH_CHECK(0 <= p.hits && p.hits <= p.active && p.active <= slots, "Malformed DMA plan");

        // Schedule W13 for every expert before starting W2.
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
    }
};
} // namespace ready
