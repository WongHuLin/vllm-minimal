// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
namespace ready {
constexpr int dma_bit = 1 << 16, host_bit = 1 << 15;
// Stream writes use the default system fence. This acquire orders all CTA
// cp.async reads after publication, using the CTA vote as a barrier.
__device__ __forceinline__ long long tick() {
    long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v) :: "memory");
    return v;
}
__device__ __forceinline__ bool wait(const unsigned* flag, unsigned epoch) {
    bool fallback=false;
    if (!threadIdx.x) {
        unsigned v;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
        if (v!=epoch) {
            long long a=tick(), now;
            do {
                __nanosleep(128);
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
                now=tick();
            } while (v!=epoch && now-a<20000000LL);
            // A timeout reads mapped host data without touching the DMA destination.
            fallback=v!=epoch;
        }
    }
    return __syncthreads_or(fallback);
}

// jobs[hits:active] feed the current GEMMs; jobs[active:active+extra]
// fill empty slots for future steps. Each entry is (tag, W13a, W13b, W2).
struct Packet {
    int hits, active, extra;
    int4 jobs[128];
    // Immutable pinned source, disjoint from the per-layer scratch above.
    alignas(64) int ids[128];
};
struct Route {
    Packet* packet;
    const int* units;
    __device__ void enqueue(int rank, int tag) const {
        int s = (tag >> 7) & 127;
        packet->jobs[rank] = make_int4(tag, units[3*s], units[3*s+1], units[3*s+2]);
    }
    __device__ int publish(int rank, int tag, int hits, int active) const {
        if (!packet) return tag;
        if (!threadIdx.x) { packet->hits=hits; packet->active=active; packet->extra=0; }
        if (rank < hits || rank >= active) return tag;
        // EMA admits only into slots with no pending readers.
        enqueue(rank,tag);
        return tag | dma_bit;
    }
};
}
