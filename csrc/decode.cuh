// SPDX-License-Identifier: Apache-2.0
// Each row has eight distinct expert IDs from topk. Decode routes use a
// token bitmask per expert. Wide batches use counts and stable tile ranks.
#pragma once
#include "split.cuh"
namespace {
template<bool SplitCPU, bool Wide=false>
__global__ void compact_decode(const int* ids, int m, int slots, int pitch, int* state,
        float* heat, int* last, int step, int* counters, int2* list, Mailbox* box, int* sorted, int* owners, Plan* plan, ready::Route route, Scores policy,
        const int4* input, int4* gate_up, adaptive::Gain gain, int* ranks) {
    constexpr int M=16;
    using Scan=cub::BlockScan<int,experts>;
    __shared__ typename Scan::TempStorage scratch;
    __shared__ unsigned masks[experts];
    __shared__ int resident[experts], offsets[experts], tags[experts];
    int e=threadIdx.x;
    int old=e<slots ? state[e] : -1;
    int n=8*m;
    resident[e]=-1;
    int count=0;
    float hsum=0;
    if constexpr(Wide) {
        // count_tiles provides stable ranks within each 256-route tile.
        // Prefix its histogram over *all* tiles before choosing CPU groups.
        for(int p=0; p<n; p+=tile) {
            int& entry=ranks[n+(p/tile)*experts+e];
            int size=entry;
            entry=count;
            count+=size;
        }
        masks[e]=count;
        hsum=policy.sum(e);  // update_heat already consumed each request in order.
    } else {
        masks[e]=0;
        for(int p=e;p<n+experts*(M-1);p+=experts) sorted[p]=n;
    }
    __syncthreads();
    if(old>=0) resident[old]=e;
    if constexpr(!Wide)
        for(int p=e;p<n;p+=experts) atomicOr(masks+ids[p],1u<<(p/8));
    __syncthreads();
    unsigned mask=masks[e];
    int hit=resident[e];
    if constexpr(!Wide) {
        count=__popc(mask);
        if(count) last[e]=step;
        #pragma unroll 4
        for(int j=0;j<m;j++){
            float h=__fadd_rn(__fmul_rn(heat[128*j+e],0.9170040432f),float((mask>>j)&1));
            heat[128*j+e]=h;
            if(SplitCPU || policy.ema) hsum=__fadd_rn(hsum,h);
        }
    }
    int logical=__syncthreads_count(count>0);
    if (!e && policy.totals) policy.totals[0]+=logical;
    int jobs=0, groups=0, cpu_base=0;
    if constexpr(SplitCPU) {
        auto d=splitcost::choose<Wide>(m,slots,old,hit,count,hsum,
                                 logical,masks,counters+9,gain);
        jobs=d.jobs;
        groups=d.groups;
        if (d.take) {
            int offset=d.offset;
            if constexpr(Wide) cpu_base=-1-offset;
            else for(unsigned left=mask;left;left&=left-1) {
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
        if(!e) {
            list[0]=make_int2(jobs,0);
            box->jobs=jobs;
            counters[0]+=jobs; counters[1]+=groups; counters[2]++; counters[3]+=(jobs>0);
        }
    }
    int cold=__syncthreads_count(count && hit<0);
    if (!e) counters[5]+=cold+groups;
    if constexpr (SplitCPU && !Wide) {
        // The same block publishes the routes and the CPU input. Only
        // gather when there are jobs; the event after this CTA fences both.
        for(int j=0;j<jobs;j++) {
            int p=list[j+1].x;
            auto out=reinterpret_cast<int4*>(box->x[j]);
            out[e]=input[(p/8)*256+e];
            out[e+128]=input[(p/8)*256+e+128];
            gate_up[p*192+e]=make_int4(0,0,0,0);
            if (e<64) gate_up[p*192+e+128]=make_int4(0,0,0,0);
        }
    }
    int size=((count+M-1)/M)*M;
    int rank=hit;
    offsets[e]=0;
    __syncthreads();
    if(!cold) {
        // No GPU demand fills. CPU groups may still consume holes below.
        if(e<slots) state[pitch+e]=(old>=0 && masks[old]) ? 0 : min(state[pitch+e]+1,1000000000);
        if(count) tags[e]=hit*experts+e;
        if(!e){
            plan->active=plan->hits=0;
            if(route.packet) route.packet->hits=route.packet->active=route.packet->extra=0;
        }
    } else {
        rank=plan_ema(count,slots,state,plan,pitch,M,hsum,policy);
        int tag=plan->owner[e];
        tags[e]=route.publish(rank,tag,plan->hits,plan->active);
        int bypass=__syncthreads_count(count && (tag & ready::host_bit));
        if(!e) counters[4]+=bypass;
    }
    if constexpr(SplitCPU) {
        const int tiles=splitcost::tiles16<Wide>(count);
        const int mapped=splitcost::tiles16<Wide>(count && (tags[e]&ready::host_bit) ? count : 0);
        if (!e) box->sample={tiles,mapped,plan->active-plan->hits,n-jobs,groups};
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
    int offset=count ? offsets[rank] : cpu_base;
    __syncthreads();
    offsets[e]=offset;
    __syncthreads();
    for(int p=e;p<n;p+=experts){
        int id=ids[p];
        int row;
        if constexpr(Wide) {
            int base=offsets[id];
            int index=ranks[n+(p/tile)*experts+id]+ranks[p];
            if(base<0) {
                int j=-1-base+index;
                list[j+1]=box->routes[j]=make_int2(p,id);
                continue;
            }
            row=base+index;
        } else {
            unsigned seen=masks[id];
            if(!seen)continue;
            row=offsets[id]+__popc(seen&((1u<<(p/8))-1));
        }
        sorted[row]=p;
        if(row%M==0)owners[row/M]=tags[id];
    }

    // After GPU demand, only unclaimed holes can take CPU experts.
    if constexpr (SplitCPU) {
        if (!groups) return;
        bool hole = e < slots && state[e] == -1;
        int extra = min(groups, __syncthreads_count(hole));
        if (!extra) return;

        // The preceding CTA vote also fences the last reads of routing scratch.
        int *holes = tags, *scores = resident, *ties = offsets;
        int pos;
        Scan(scratch).ExclusiveSum(int(hole), pos);
        if (hole) holes[pos] = e;

        // The original mask survives even after CPU routing clears count.
        bool candidate = mask && !count;
        int score = candidate ? __float_as_int(hsum) : -1;
        int tie = ema_tie(e, splitcost::uses<Wide>(mask), M);
        scores[e] = score;
        ties[e] = tie;
        __syncthreads();
        if (!e) {
            route.packet->extra = extra;
            counters[13] += extra;
        }
        if (candidate) {
            // Only read the secondary key on ties. Passing it eagerly
            // to a comparator makes nvcc unroll the whole loop on SM86.
            int r = 0;
            for (int i = 0; i < experts; ++i)
                r += scores[i] > score || (scores[i] == score && ties[i] < tie);
            if (r < extra) {
                int dest = holes[r];
                state[pitch + dest] = 0;
                // The copy stream publishes the owner after W2.
                route.enqueue(plan->active + r, dest * experts + e);
            }
        }
    }
}
} // namespace
