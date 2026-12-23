// SPDX-License-Identifier: Apache-2.0
#pragma once

// A single grid has four copy CTAs followed by the normal 144 Marlin
// CTAs. They operate on disjoint slot sets. Neither set ever waits on
// the other. Grid completion makes the new weights visible to cold work.
namespace pf {
constexpr int loaders = 4, trace_offset = 8, math_ctas = 144, cols = trace_offset + math_ctas + 1;
constexpr int unit = 49152;  // 768 KiB as int4

__device__ __forceinline__ long long timer() {
    long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

template<bool Trace>
__device__ __forceinline__ void copy(const int4* __restrict__ host, int4* __restrict__ bank,
        const int* units, int num_units, const Plan* plan, int pieces, long long* times) {
    const int worker = blockIdx.x;
    const int hits = plan->hits, count = plan->prefetched;
    if constexpr (Trace) {
        if (!worker && !threadIdx.x) {
            times[2*(cols-1)] = count;
            times[2*(cols-1)+1] = hits;
        }
    }
    if (!count) return;
    if constexpr (Trace) {
        if (!threadIdx.x) times[2*worker] = timer();
        __syncthreads();
    }
    constexpr int stride = loaders * 128;
    constexpr int unroll = 8;
    static_assert(unit % (stride*unroll) == 0);
    for (int j = 0; j < count; ++j) {
        const int tag = plan->load[hits+j];
        const int expert = tag & 127, slot = (tag >> 7) & 127;
        for (int u = 0; u < pieces; ++u) {
            const int id = units[3*slot+u];
            assert(static_cast<unsigned>(id) < num_units);
            const int4* src = host + (expert*pieces+u)*unit;
            int4* dst = bank + int64_t(id)*unit;
            for (int i = worker*128 + threadIdx.x; i < unit; i += stride*unroll) {
                int4 x[unroll];
                #pragma unroll
                for (int k=0;k<unroll;k++) x[k] = src[i + k*stride];
                #pragma unroll
                for (int k=0;k<unroll;k++) dst[i + k*stride] = x[k];
            }
        }
    }
    if constexpr (Trace) {
        __syncthreads();
        if (!threadIdx.x) times[2*worker+1] = timer();
    }
}

template<bool Trace>
__global__ void serial(const int4* host, int4* bank, const int* units, int num_units,
                       const Plan* plan, int pieces, long long* times) {
    copy<Trace>(host,bank,units,num_units,plan,pieces,times);
}
} // namespace pf
