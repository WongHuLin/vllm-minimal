// SPDX-License-Identifier: Apache-2.0
// First wave DAG for the A10 and one Sapphire Rapids socket. Every candidate
// consists of complete expert groups. All costs are integer microseconds.
namespace splitcost {
constexpr int cap=adaptive::routes_max;

// Compact decode stores token bitmaps, wide routing stores counts for
// the whole ragged batch. A row has at most one route per expert.
template<bool Wide>
__device__ int uses(unsigned value) {
    return Wide ? int(value) : __popc(value);
}

template<bool Wide>
__device__ int tiles16(int count) {
    if constexpr (!Wide)
        return __syncthreads_count(count>0)+__syncthreads_count(count>16);
    int value=(count+15)/16, total=0;
    // Up to ceil(288/16)=18 tiles per expert. Sum the five bit planes.
    static_assert(ht_max_rows <= 31*16);
    #pragma unroll
    for(int bit=1;bit<=16;bit*=2)
        total+=bit*__syncthreads_count(value & bit);
    return total;
}

struct Decision {int jobs, groups, offset; bool take;};
template<bool Wide>
__device__ Decision choose(int rows, int slots, int old, int hit, int count,
            float score, int logical, unsigned* masks, int* stats, adaptive::Gain gain) {
    int e=threadIdx.x;
    bool miss=count && hit<0;
    int cold=__syncthreads_count(miss);
    if (!cold) return {0,0,0,false};
    __shared__ int cold_score[128], idle[128], priority[128], group[experts], best;
    // For a cold expert with rank r (hottest first), EMA assigns a slot
    // iff at least r+1 unused victims have strictly smaller scores.
    int bits=__float_as_int(score);
    priority[e]=bits;
    cold_score[e]=miss?bits:-1;
    if (miss && cold==1) best=e;
    __syncthreads();
    int price=e>=slots ? INT_MAX : old<0 ? -1 : masks[old] ? INT_MAX : priority[old];
    int tiles=Wide ? tiles16<true>(count) : logical+__syncthreads_count(count>16);
    if (cold==1) {
        // One vote answers the EMA eligibility question. No victim or
        // candidate sort, and either all of the routes move or none.
        int id=best;
        int routes=uses<Wide>(masks[id]);
        bool admit=__syncthreads_or(price<priority[id]);
        int group_tiles=(routes+15)/16;
        int base=predict(gain,rows,tiles,1,admit,admit?0:group_tiles,0,0);
        int cpu=predict(gain,rows,tiles-group_tiles,1,0,0,routes,1);
        int penalty=admit ? min(100,int(__int_as_float(priority[id])*8.3f)) : 0;
        bool use=routes<=cap && cpu+penalty<base;
        if (!e) {
            stats[0]+=use && routes>1;
            stats[1]+=use && routes>1 ? routes : 0;
            stats[2]=max(stats[2],use?routes:0);
            stats[3]++;
        }
        __syncthreads();
        return {use?routes:0,int(use),0,use && miss};
    }
    idle[e]=price;
    __syncthreads();
    bool load=false;
    if (miss) {
        int balance=0;
        int tie=ema_tie(e,count,16);
        #pragma unroll 4
        for (int i=0;i<128;i++) {
            int p=cold_score[i];
            int t=ema_tie(i,uses<Wide>(masks[i]),16);
            balance+=(idle[i]<bits)-(p>bits || (p==bits && t<tie));
        }
        load=balance>0;
    }
    int dma=__syncthreads_count(load);
    int mapped=Wide ? tiles16<true>(miss && !load ? count : 0)
                    : cold-dma+__syncthreads_count(miss && !load && count>16);
    // Prefer whole groups with high exposed PCIe savings per route. Within
    // each cost class, lower EMA goes first. No eligible prefix is mandatory.
    bool eligible=miss && count<=cap;
    constexpr int shift=Wide ? 21 : 24;
    priority[e]=eligible ? (int(load)<<30)|(count<<shift)|(bits>>(31-shift)) : INT_MAX;
    int base=predict(gain,rows,tiles,cold,dma,mapped,0,0);
    if (!e) best=base*256;
    group[e]=0;
    __syncthreads();
    int rank=eligible ? rank_key(priority,e,128) : 128;
    if (rank<experts) {
        // A skipped refill can generate future traffic. Approximate the next
        // activation probability by the normalized, live-request EMA sum.
        int future=load ? min(100,int(score*8.3f)) : 0;
        group[rank]=count | (int(load)<<9) | (future<<16);
    }
    __syncthreads();
    int jobs=0, loaded=0, extra=0, extra_mapped=0, penalty=0;
    if (e<cold) {
        #pragma unroll 1
        for (int i=0;i<=e;i++) {
            int q=group[i], l=(q>>9)&1, size=q&511;
            jobs+=size;
            loaded+=l;
            int more=(size-1)/16;
            extra+=more;
            if(!l) extra_mapped+=more;
            penalty+=q>>16;
        }
        if (jobs<=cap) {
            int trial=predict(gain,rows,tiles-e-1-extra,cold,dma-loaded,mapped-e-1+loaded-extra_mapped,jobs,e+1);
            atomicMin(&best, (trial+penalty)*256+e+1);
        }
    }
    __syncthreads();
    int groups=best&255;
    // Convert the chosen prefix to contiguous mailbox offsets in expert order.
    bool take=rank<groups;
    int offset=0;
    if (take) for(int j=0;j<rank;j++) offset+=group[j]&511;
    int total=0;
    for (int j=0;j<groups;j++) total+=group[j]&511;
    int multiple=__syncthreads_count(take && count>1);
    if (!e) {
        stats[3]++;
        stats[0]+=multiple;
        stats[1]+=total-(groups-multiple);
        stats[2]=max(stats[2],total);
    }
    return {total,groups,offset,take};
}
} // namespace splitcost
