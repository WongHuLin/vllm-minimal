// Kernel-only experiment. Each row has eight distinct expert IDs from topk.
// A 32-bit mask is the stable, token-ordered list of routes for an expert.
#pragma once
#include "split.cuh"
namespace {
template<bool SplitCPU>
__global__ void compact_decode(const int* ids, int m, int slots, int pitch, int* state,
        float* heat, int* last, int step, int* miss, int* counters, const int* allow,
        int limit, int2* list, Mailbox* box, int* sorted, int* owners, Plan* plan, ready::Route route, Scores policy, bool dynamic, int* stats, bool record,
        const int4* input, int4* gate_up) {
    constexpr int M=16;
    using Scan=cub::BlockScan<int,experts>;
    __shared__ typename Scan::TempStorage scratch;
    __shared__ unsigned masks[experts];
    __shared__ int resident[experts], offsets[experts], tags[experts];
    int e=threadIdx.x;
    int old=e<slots ? state[e] : -1;
    int n=8*m;
    masks[e]=0;
    resident[e]=-1;
    for(int p=e;p<n+experts*(M-1);p+=experts) sorted[p]=n;
    __syncthreads();
    if(old>=0) resident[old]=e;
    for(int p=e;p<n;p+=experts) atomicOr(masks+ids[p],1u<<(p/8));
    int holes=__syncthreads_count(e<slots && old<0);
    unsigned mask=masks[e];
    int count=__popc(mask), hit=resident[e];
    if(count) last[e]=step;
    float hsum=0;
    #pragma unroll 4
    for(int j=0;j<m;j++){
        float h=__fadd_rn(__fmul_rn(heat[128*j+e],0.9170040432f),float((mask>>j)&1));
        heat[128*j+e]=h;
        if(SplitCPU || policy.ema) hsum=__fadd_rn(hsum,h);
    }
    int logical=__syncthreads_count(count>0);
    if (!e && policy.totals) policy.totals[0]+=logical;
    int jobs=0, groups=0;
    if constexpr(SplitCPU) {
      if (dynamic) {
        int* trace=record ? box->estimate : nullptr;
        if (!e && record) for(int k=0;k<4;k++) trace[k]=0;
        auto d=splitcost::choose(m,slots,old,hit,count,policy.index?policy.sum(e):hsum,
                                 logical,masks,allow,stats,trace);
        jobs=d.jobs;
        groups=d.groups;
        if (d.take) {
            int offset=d.offset;
            for(unsigned left=mask;left;left&=left-1) {
                int row=(__ffs(left)-1)*8;
                int p=row;
                #pragma unroll
                for(int k=1;k<8;k++) if(ids[row+k]==e) p=row+k;
                list[offset+1]=box->routes[offset]=make_int2(p,e);
                offset++;
            }
            masks[e]=0;
            count=0;
        }
      } else {
        bool eligible=!holes && hit<0 && count==1 && allow[e] && hsum<=1.5f;
        int rank,total;
        Scan(scratch).ExclusiveSum(int(eligible),rank,total);
        __syncthreads();
        groups=jobs=min(total,limit);
        if(eligible && rank<jobs) {
            int row=(__ffs(mask)-1)*8;
            int p=row;
            #pragma unroll
            for(int k=1;k<8;k++) if(ids[row+k]==e) p=row+k;
            list[rank+1]=box->routes[rank]=make_int2(p,e);
            masks[e]=0;
            count=0;
        }
      }
        if(!e) {
            list[0]=make_int2(jobs,0);
            box->jobs=jobs;
            counters[0]+=jobs; counters[1]+=groups; counters[2]++; counters[3]+=(jobs>0);
        }
    }
    int cold=__syncthreads_count(count && hit<0);
    if constexpr (SplitCPU) {
        // The same block publishes the routes and the CPU input. Only
        // gather when there are jobs; the event after this CTA fences both.
        if (dynamic) {
            for(int j=0;j<jobs;j++) {
                int p=list[j+1].x;
                auto out=reinterpret_cast<int4*>(box->x[j]);
                out[e]=input[(p/8)*256+e];
                out[e+128]=input[(p/8)*256+e+128];
                gate_up[p*192+e]=make_int4(0,0,0,0);
                if (e<64) gate_up[p*192+e+128]=make_int4(0,0,0,0);
            }
        }
    }
    int size=((count+M-1)/M)*M;
    int rank=hit;
    offsets[e]=0;
    __syncthreads();
    if(!cold) {
        // Includes banks with inactive holes. No victim sort or cache writes.
        if(e<slots) state[pitch+e]=(old>=0 && masks[old]) ? 0 : min(state[pitch+e]+1,1000000000);
        if(count) tags[e]=hit*experts+e;
        if(!e){
            plan->active=plan->hits=0;*miss=groups;
            if(route.packet) route.packet->hits=route.packet->active=0;
        }
    } else {
        rank=policy.ema ? plan_ema(count,slots,state,plan,pitch,M,policy.index?policy.sum(e):hsum,policy)
                        : plan_slots(size,slots,state,plan,pitch,count,M);
        int tag=plan->owner[e];
        tags[e]=route.publish(rank,tag,plan->hits,plan->active,slots);
        int bypass=__syncthreads_count(count && (tag & (1<<15)));
        int fused=__syncthreads_count(count && (tag & (1<<14)));
        if(!e){counters[4]+=bypass; counters[5]+=fused; *miss=cold+groups;}
    }
    if(count) offsets[rank]=size;
    __syncthreads();
    int base,end;
    Scan(scratch).ExclusiveSum(offsets[e],base,end);
    __syncthreads();
    offsets[e]=base;
    if(route.packet) {
        if(!e){plan->begin[0]=0; plan->begin[1]=end;}
    } else if(e%slots==0) plan->begin[e/slots]=base;
    if(!e) plan->begin[(experts+slots-1)/slots]=end;
    __syncthreads();
    int offset=count ? offsets[rank] : 0;
    __syncthreads();
    offsets[e]=offset;
    __syncthreads();
    for(int p=e;p<n;p+=experts){
        int id=ids[p];
        unsigned seen=masks[id];
        if(!seen)continue;
        int row=offsets[id]+__popc(seen&((1u<<(p/8))-1));
        sorted[row]=p;
        if(row%M==0)owners[row/M]=tags[id];
    }
}
} // namespace
