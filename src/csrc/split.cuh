// SPDX-License-Identifier: Apache-2.0
// First wave DAG for the A10 and one Sapphire Rapids socket. Every candidate
// consists of complete expert groups. All costs are integer microseconds.
namespace splitcost {
constexpr int cap = 24;
struct Estimate { int cpu, gpu, total; };
__device__ __forceinline__ int cpu_us(int jobs, int groups) {
    if (!jobs) return 0;
    // 32 physical cores + SMT. See cal1.csv and firstprobe1.csv.
    // Repeated panels and worker frequency give different slopes. Blend
    // the two clocks and keep a margin for sparse odd route counts.
    if (jobs==1) return 34;
    if (jobs==2) return 49;
    return jobs>=3*groups ? 16*jobs+5 : 19*jobs+((jobs&1)?12:5);
}
__device__ __forceinline__ Estimate predict(int rows,int tiles,int cold,int dma,
                                            int host_tiles,int jobs,int groups) {
    // DMA (2.25 MiB/owner) can occupy the hit compute window. Mapped loads
    // start after hot work and contend for the same uplink, not a second bus.
    int gpu_compute=28+5*tiles+(8*rows-jobs)/22;
    int mapped=91*host_tiles;
    int exposed=max(0,100*dma+36-gpu_compute);
    int gpu=gpu_compute + mapped + max(exposed, dma?11+6*dma:0);
    int cpu=cpu_us(jobs,groups);
    // The host submits W13/W2 transfers before starting CPU workers.
    int cpu_finish=jobs ? 7 + 6*dma + cpu : 0;
    int gather=jobs ? 2+(jobs+5)/6 : 0;
    int join=jobs ? 4+(jobs+5)/6 : 0;
    int common=19+(cold?8:0)+gather;
    return {cpu,gpu,common+max(gpu,cpu_finish)+join};
}

struct Decision {int jobs, groups, offset; bool take;};
__device__ Decision choose(int rows, int slots, int old, int hit, int count,
            float score, int logical, unsigned* masks, const int* allow, int* stats, int* trace) {
    int e=threadIdx.x;
    bool miss=count && hit<0;
    int cold=__syncthreads_count(miss);
    if (!cold) return {0,0,0,false};
    __shared__ int cold_score[128], idle[128], priority[128], group[cap], best;
    // For a cold expert with rank r (hottest first), EMA assigns a slot
    // iff at least r+1 unused victims have strictly smaller scores.
    int bits=__float_as_int(score);
    priority[e]=bits;
    cold_score[e]=miss?bits:-1;
    if (miss && cold==1) best=e;
    __syncthreads();
    int price=e>=slots ? INT_MAX : old<0 ? -1 : masks[old] ? INT_MAX : priority[old];
    int tiles=logical+__syncthreads_count(count>16);
    if (cold==1) {
        // One vote answers the EMA eligibility question. No victim or
        // candidate sort, and either all of the routes move or none.
        int id=best;
        int routes=__popc(masks[id]);
        bool admit=__syncthreads_or(price<priority[id]);
        int group_tiles=1+(routes>16);
        Estimate base=predict(rows,tiles,1,admit,admit?0:group_tiles,0,0);
        Estimate cpu=predict(rows,tiles-group_tiles,1,0,0,routes,1);
        int penalty=admit ? min(100,int(__int_as_float(priority[id])*8.3f)) : 0;
        bool use=routes<=cap && allow[id] && cpu.total+penalty<base.total;
        if (!e) {
            if (stats) {
                stats[0]+=use && routes>1;
                stats[1]+=use && routes>1 ? routes : 0;
                stats[2]=max(stats[2],use?routes:0);
                stats[3]++;
            }
            if (trace) {
                trace[0]=use?cpu.cpu:0;
                trace[1]=use?cpu.gpu:base.gpu;
                trace[2]=use?cpu.total:base.total;
                trace[3]=base.total;
            }
        }
        __syncthreads();
        return {use?routes:0,int(use),0,use && miss};
    }
    idle[e]=price;
    __syncthreads();
    bool load=false;
    if (miss) {
        int balance=0;
        int tie=e+(count>16?0:128);
        #pragma unroll 4
        for (int i=0;i<128;i++) {
            int p=cold_score[i];
            int t=i+(__popc(masks[i])>16?0:128);
            balance+=(idle[i]<bits)-(p>bits || (p==bits && t<tie));
        }
        load=balance>0;
    }
    int dma=__syncthreads_count(load);
    int mapped=cold-dma+__syncthreads_count(miss && !load && count>16);
    // Prefer whole groups with high exposed PCIe savings per route. Within
    // each cost class, lower EMA goes first. No eligible prefix is mandatory.
    bool eligible=miss && count<=cap && allow[e];
    priority[e]=eligible ? (int(load)<<30)|(count<<24)|(bits>>7) : INT_MAX;
    Estimate base=predict(rows,tiles,cold,dma,mapped,0,0);
    if (!e) best=base.total*256;
    if (e<cap) group[e]=0;
    __syncthreads();
    int rank=eligible ? rank_key(priority,e,128) : 128;
    if (rank<cap) {
        // A skipped refill can generate future traffic. Approximate the next
        // activation probability by the normalized, live-request EMA sum.
        int future=load ? min(100,int(score*8.3f)) : 0;
        group[rank]=count | (int(load)<<8) | (future<<16);
    }
    __syncthreads();
    int jobs=0, loaded=0, extra=0, extra_mapped=0, penalty=0;
    Estimate trial=base;
    if (e<cap && group[e]) {
        #pragma unroll 1
        for (int i=0;i<=e;i++) {
            int q=group[i], l=(q>>8)&1;
            jobs+=q&255;
            loaded+=l;
            extra+=((q&255)>16);
            extra_mapped+=(!l && (q&255)>16);
            penalty+=q>>16;
        }
        if (jobs<=cap) {
            trial=predict(rows,tiles-e-1-extra,cold,dma-loaded,mapped-e-1+loaded-extra_mapped,jobs,e+1);
            atomicMin(&best, (trial.total+penalty)*256+e+1);
        }
    }
    __syncthreads();
    int groups=best&255;
    if (e==(groups?groups-1:0)) {
        if (trace) {
            trace[0]=(groups?trial:base).cpu;
            trace[1]=(groups?trial:base).gpu;
            trace[2]=(groups?trial:base).total;
            trace[3]=base.total;
        }
        if (stats) stats[3]++;
    }
    __syncthreads();
    // Convert the chosen prefix to contiguous mailbox offsets in expert order.
    bool take=rank<groups;
    int offset=0;
    if (take) for(int j=0;j<rank;j++) offset+=group[j]&255;
    int total=0;
    for (int j=0;j<groups;j++) total+=group[j]&255;
    int multiple=__syncthreads_count(take && count>1);
    if (!e && stats) {
        stats[0]+=multiple;
        stats[1]+=total-(groups-multiple);
        stats[2]=max(stats[2],total);
    }
    return {total,groups,offset,take};
}
} // namespace splitcost
