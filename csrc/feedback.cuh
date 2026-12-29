// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <chrono>
#include "timing.h"

// Each CPU bridge has one stream. The compact CTA publishes the *actual*
// post-split GPU plan, not the estimate made while walking candidate prefixes.
namespace adaptive {
constexpr int routes_max = ht_max_routes;
struct Sample {
    int tiles, mapped, dma, gpu_routes, groups;
};
struct Tracker {
    Gain gain;
    struct Span {
        cudaEvent_t start=nullptr,end=nullptr;
        Sample sample{};
        bool valid=false;
    } spans[2];
    int next=0;
    void init() {
        for (auto& p:spans) {
            cuda_check(cudaEventCreate(&p.start));
            cuda_check(cudaEventCreate(&p.end));
        }
    }
    ~Tracker() {
        for(auto& p:spans) {
            if (p.start) cudaEventDestroy(p.start);
            if (p.end) cudaEventDestroy(p.end);
        }
    }
    static void observe(float& value, float ratio) {
        // Reject long host scheduling stalls and clip isolated outliers.
        if (!(ratio>0 && ratio<4)) return;
        float target=std::clamp(ratio,0.60f,1.80f);
        value+=(target-value)*(1.f/32);
    }
    void start(cudaStream_t s) {
        cuda_check(cudaEventRecord(spans[next].start,s));
    }
    void end(cudaStream_t s) {
        cuda_check(cudaEventRecord(spans[next].end,s));
    }
    void collect(Span& prev) {
        if (!prev.valid) return;
        // Never wait on a timing event. The next layer's existing plan
        // fence already follows the previous W2 on this stream.
        cudaError_t status=cudaEventQuery(prev.end);
        if(status==cudaErrorNotReady) return;
        cuda_check(status);
        float ms=0;
        cuda_check(cudaEventElapsedTime(&ms,prev.start,prev.end));
        prev.valid=false;
        const auto& p=prev.sample;
        float elapsed=1000*ms;
        float basis=compute_prior(p.tiles,p.gpu_routes);
        // Estimate the slope of mapped traffic only in read-heavy layers.
        // DMA-only waits are not evidence that resident math slowed down.
        if(!p.dma && !p.mapped) observe(gain.compute,elapsed/basis);
        if(p.mapped && basis*gain.compute>=100*p.dma+36)
            observe(gain.mapped,(elapsed-basis*gain.compute)/(91*p.mapped));
    }
    void finish(Sample current,int n,float us) {
        if (n) {
            observe(gain.cpu,us/cpu_prior(n,current.groups));
        }
        collect(spans[next^1]);
        spans[next].sample=current;
        spans[next].valid=true;
        next^=1;
    }
};
}
