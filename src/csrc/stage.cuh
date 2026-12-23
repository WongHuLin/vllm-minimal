// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda.h>
#include <chrono>
#include <memory>

namespace ready {
constexpr int unit_bytes=768*1024;
struct Resources {
    int gpu=-1;
    cudaStream_t transfer=nullptr, stream=nullptr;
    cudaEvent_t planned=nullptr, joined=nullptr, consumed=nullptr;
    unsigned* flags=nullptr;
    Packet *host=nullptr,*device=nullptr;
    unsigned epoch=0;
    void initialize(int id,cudaStream_t current) {
        stream=current; gpu=id;
        cuda_check(cudaStreamCreateWithFlags(&transfer,cudaStreamNonBlocking));
        for (auto e:{&planned,&joined,&consumed}) cuda_check(cudaEventCreateWithFlags(e,cudaEventDisableTiming));
        cuda_check(cudaHostAlloc(&host,sizeof(Packet),cudaHostAllocMapped));
        cuda_check(cudaHostGetDevicePointer(&device,host,0));
        cuda_check(cudaMalloc(&flags,256*sizeof(unsigned)));
        cuda_check(cudaMemsetAsync(flags,0,256*sizeof(unsigned),stream));
    }
    ~Resources() {
        if (transfer) { cudaStreamSynchronize(transfer); cudaStreamDestroy(transfer); }
        for (auto e:{planned,joined,consumed}) if (e) cudaEventDestroy(e);
        if (host) cudaFreeHost(host);
        if (flags) cudaFree(flags);
    }
};
thread_local std::unique_ptr<Resources> context;
inline Resources& resources(int gpu,cudaStream_t stream) {
    if(!context) {
        auto p=std::make_unique<Resources>();
        p->initialize(gpu,stream);
        context=std::move(p);
    }
    auto& r=*context;
    STD_TORCH_CHECK(r.gpu==gpu && r.stream==stream,"DMA pool is single-device, single-stream");
    if (++r.epoch==0) {
        cuda_check(cudaMemsetAsync(r.flags,0,256*sizeof(unsigned),stream));
        ++r.epoch;
    }
    return r;
}
struct Ticket {
    Resources *r;
    int *state;
    int slots;
    bool committed=false;
    ~Ticket(){
        // A failed publication must not expose stale valid owners. The bounded
        // CTA fallback terminates even if no further flags can be published.
        if(!r || committed) return;
        cudaStreamSynchronize(r->transfer);
        cudaStreamSynchronize(r->stream);
        cudaMemsetAsync(state,0xff,slots*sizeof(int),r->stream);
        cudaStreamSynchronize(r->stream);
    }
    void submit(const void* h13, const void* h2, void* bank, int units,
                cudaEvent_t plan_event, long long* profile) {
        using Clock=std::chrono::steady_clock;
        auto start=profile ? Clock::now() : Clock::time_point{};
        cuda_check(cudaEventSynchronize(plan_event));
        auto issue=profile ? Clock::now() : Clock::time_point{};
        const Packet& p=*r->host;
        int a=p.active, h=p.hits;
        STD_TORCH_CHECK(0<=h && h<=slots && h<=a && a<=128,"Malformed DMA plan");
        int copies[2]={};
        int first=std::min(a,slots), tail=std::max(a-slots,slots);
        auto copy=[&](int lo,int hi,int part) {
            int pieces=part ? 1:2;
            for(int i=lo;i<hi;i++){
                auto j=p.jobs[i];
                int e=j.x&127;
                int d0=part ? j.w:j.y;
                STD_TORCH_CHECK(unsigned(d0)<units && (part || unsigned(j.z)<units),"DMA unit out of range");
                auto src=static_cast<const char*>(part?h2:h13)+size_t(e)*pieces*unit_bytes;
                int n=(!part && j.z!=j.y+1)?2:1;
                for(int k=0;k<n;k++){
                    auto dst=static_cast<char*>(bank)+size_t(k ? j.z:d0)*unit_bytes;
                    cuda_check(cudaMemcpyAsync(dst,src+k*unit_bytes,unit_bytes*(pieces/n),cudaMemcpyHostToDevice,r->transfer));
                }
                copies[part]+=n;
                auto flag=reinterpret_cast<CUdeviceptr>(r->flags+part*128+e);
                STD_TORCH_CHECK(cuStreamWriteValue32(r->transfer,flag,r->epoch,CU_STREAM_WRITE_VALUE_DEFAULT)
                                == CUDA_SUCCESS,"DMA release failed");
            }
        };
        if(h<a) {
            copy(h,first,0);
            copy(h,first,1);
            if(a>slots) {
                // Consumed is recorded AFTER W2. No CTA in either projection
                // depends on a flag published after this wait.
                cuda_check(cudaEventRecord(r->consumed,r->stream));
                cuda_check(cudaStreamWaitEvent(r->transfer,r->consumed));
                copy(tail,a,0);
                copy(tail,a,1);
            }
            cuda_check(cudaEventRecord(r->joined,r->transfer));
            cuda_check(cudaStreamWaitEvent(r->stream,r->joined));
        }
        if(profile) {
            profile[0]=std::chrono::duration_cast<std::chrono::nanoseconds>(issue-start).count();
            profile[1]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-issue).count();
            profile[2]=first-h; profile[3]=std::max(a-tail,0); profile[4]=a-first;
            profile[5]=copies[0]; profile[6]=copies[1]; profile[7]=r->epoch;
        }
        committed=true;
    }
};
}
