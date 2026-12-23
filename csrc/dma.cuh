// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

// One flag per expert and projection. Null flags mean the original Marlin path.
struct Fetch {
    const int4* host;
    const int* ready;
    int* counts;
    unsigned timeout_ns;

    __device__ bool bypass(int expert) const {
        if (!ready) return false;
        bool use_host = false;
        if (!threadIdx.x) {
            unsigned done;
            const int* flag = ready + expert;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(done) : "l"(flag) : "memory");
            if (!done) {
                atomicAdd(counts, 1);
                unsigned long long start, now;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
                do {
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                    if (now - start >= timeout_ns) {
                        atomicAdd(counts + 1, 1);
                        use_host = true;
                        break;
                    }
                    __nanosleep(128);
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                 : "=r"(done) : "l"(flag) : "memory");
                } while (!done);
            }
        }
        // Order the whole CTA's cp.async instructions after the leader's acquire.
        return __syncthreads_or(use_host);
    }
};
