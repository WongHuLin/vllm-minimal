// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda.h>
#include <memory>

namespace ready {
constexpr int unit_bytes=768*1024;
struct Resources {
    int gpu=-1;
    cudaStream_t transfer=nullptr, stream=nullptr;
    cudaEvent_t planned=nullptr, joined=nullptr;
    unsigned* flags=nullptr;
    Packet *host=nullptr,*device=nullptr;
    unsigned epoch=0;
    void initialize(int id,cudaStream_t current) {
        stream=current; gpu=id;
        cuda_check(cudaStreamCreateWithFlags(&transfer,cudaStreamNonBlocking));
        for (auto e:{&planned,&joined}) cuda_check(cudaEventCreateWithFlags(e,cudaEventDisableTiming));
        cuda_check(cudaHostAlloc(&host,sizeof(Packet),cudaHostAllocMapped));
        cuda_check(cudaHostGetDevicePointer(&device,host,0));
        cuda_check(cudaMalloc(&flags,256*sizeof(unsigned)));
        cuda_check(cudaMemsetAsync(flags,0,256*sizeof(unsigned),stream));
    }
    ~Resources() {
        if (transfer) { cudaStreamSynchronize(transfer); cudaStreamDestroy(transfer); }
        for (auto e:{planned,joined}) if (e) cudaEventDestroy(e);
        if (host) cudaFreeHost(host);
        if (flags) cudaFree(flags);
    }
};
thread_local std::unique_ptr<Resources> context;
inline Resources& resources(int gpu,cudaStream_t stream) {
    if (context && (context->gpu != gpu || context->stream != stream)) {
        DeviceGuard old_device(context->gpu);
        context.reset();
    }
    if(!context) {
        auto p=std::make_unique<Resources>();
        p->initialize(gpu,stream);
        context=std::move(p);
    }
    auto& r=*context;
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
                cudaEvent_t plan_event) {
        cuda_check(cudaEventSynchronize(plan_event));
        const Packet& p=*r->host;
        int a=p.active, h=p.hits;
        STD_TORCH_CHECK(0<=h && h<=slots && h<=a && a<=slots,"Malformed DMA plan");
        auto copy=[&](int part) {
            int pieces=part ? 1:2;
            for(int i=h;i<a;i++){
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
                auto flag=reinterpret_cast<CUdeviceptr>(r->flags+part*128+e);
                STD_TORCH_CHECK(cuStreamWriteValue32(r->transfer,flag,r->epoch,CU_STREAM_WRITE_VALUE_DEFAULT)
                                == CUDA_SUCCESS,"DMA release failed");
            }
        };
        if(h<a) {
            copy(0);
            copy(1);
            cuda_check(cudaEventRecord(r->joined,r->transfer));
            cuda_check(cudaStreamWaitEvent(r->stream,r->joined));
        }
        committed=true;
    }
};
}
