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
__device__ __forceinline__ bool wait(const unsigned* flag, unsigned epoch, long long* times) {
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
            fallback=v!=epoch;
            if (times) {
                long long prior=times[2];
                times[2]=(fallback || prior<0) ? -((prior<0?-prior:prior)+now-a) : prior+now-a;
            }
        }
    }
    return __syncthreads_or(fallback);
}

struct Packet {
    int hits, active;
    int4 jobs[128];
};
struct Route {
    Packet* packet;
    const int* units;
    __device__ int publish(int rank, int tag, int hits, int active, int slots) const {
        if (!packet) return tag;
        if (!threadIdx.x) { packet->hits=hits; packet->active=active; }
        if (rank < hits || rank >= active) return tag;
        // Only distinct first-wave slots may be overwritten while hits run.
        // For later waves compute directly from host. After both projections,
        // transfer only the final owner of each reused slot.
        int s=(tag>>7)&127;
        packet->jobs[rank]=make_int4(tag,units[3*s],units[3*s+1],units[3*s+2]);
        return (tag & ~(1<<14)) | (rank<slots ? dma_bit : host_bit);
    }
};
}
