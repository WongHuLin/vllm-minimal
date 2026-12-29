// SPDX-License-Identifier: Apache-2.0
// One A10 / Sapphire Rapids cost model for routing (CUDA) and admission (CPU).
#pragma once
#include <cmath>

#ifdef __CUDACC__
#define VMINI_INLINE __host__ __device__ __forceinline__
#else
#define VMINI_INLINE inline
#endif

namespace adaptive {
struct Gain {
    float cpu = 1, compute = 1, mapped = 1;
};

VMINI_INLINE int cpu_prior(int jobs, int groups) {
    if (!jobs) return 0;
    if (jobs == 1) return 34;
    if (jobs == 2) return 49;
    return jobs >= 3 * groups ? 16 * jobs + 5 : 19 * jobs + ((jobs & 1) ? 12 : 5);
}

VMINI_INLINE int compute_prior(int tiles, int routes) {
    return 28 + 5 * tiles + routes / 22;
}

VMINI_INLINE int nearest(float value) {
#ifdef __CUDA_ARCH__
    return __float2int_rn(value);
#else
    return int(std::lrintf(value));
#endif
}

// Integer microseconds. DMA can overlap resident work. Mapped loads share
// the same link, and CPU workers start after the host submits the copies.
VMINI_INLINE int predict(Gain gain, int rows, int tiles, int cold, int dma,
                         int host_tiles, int jobs, int groups) {
    int compute = nearest(gain.compute * compute_prior(tiles, 8 * rows - jobs));
    int mapped = nearest(gain.mapped * (91 * host_tiles));
    int exposed = 100 * dma + 36 - compute;
    int submit = dma ? 11 + 6 * dma : 0;
    int gpu = compute + mapped + (exposed > submit ? exposed : submit);
    int cpu = jobs ? 7 + 6 * dma + nearest(gain.cpu * cpu_prior(jobs, groups)) : 0;
    int gather_join = jobs ? 6 + 2 * ((jobs + 5) / 6) : 0;
    return 19 + (cold ? 8 : 0) + (gpu > cpu ? gpu : cpu) + gather_join;
}
}  // namespace adaptive
#undef VMINI_INLINE
