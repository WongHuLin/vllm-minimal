// SPDX-License-Identifier: Apache-2.0
// Insert after the V4 EMA observation and CPU split, never before routing.
// A protected hit remains in its slot even when the cold score is larger.
struct Scores {
    const float *active, *live;
    const int* index;
    int rows, batch;
    int* totals;
    bool ema;

    __device__ float sum(int e) const {
        float result=0;
        for (int i=0;i<rows;++i) {
            int j=index?index[i]:i;
            assert(j>=-1 && j<batch);
            float h=j<0?live[128*i+e]:active[128*j+e];
            result=__fadd_rn(result,h);
        }
        return result;
    }
};

// No score uses a future token. Scores are non-negative, so their float
// bit patterns sort as signed integers. Ties stay resident. Among equal
// incoming scores, prefer a multi-tile expert, then the lower expert ID.
__device__ int plan_ema(int routes, int slots, int* state, Plan* plan, int pitch,
                        int block_size, float score, const Scores& policy) {
    __shared__ int active[experts], resident[experts], scores[experts];
    __shared__ int key[experts], order[experts], priority[experts], tie[experts];
    int e=threadIdx.x;
    active[e]=routes;
    scores[e]=__float_as_int(score);
    resident[e]=-1;
    __syncthreads();
    int old=e<slots?state[e]:-1;
    if (old>=0) resident[old]=e;
    __syncthreads();
    int hit=resident[e];
    bool hot=routes && hit>=0;
    bool candidate=routes && hit<0;
    // Idle slots by increasing price. -1 is a hole and INT_MAX is protected.
    int victim=old<0?-1:active[old]?0x7fffffff:scores[old];
    key[e]=victim;
    int hits=__syncthreads_count(hot);
    if (e<slots) order[rank_key(key,e,slots)]=e;
    __syncthreads();
    // Unique global order: hits by slot, then misses by descending score,
    // then inactive experts. Never compare the two classes by float value.
    int my_price=hot?0x7fffffff:candidate?scores[e]:-1;
    int my_tie=hot?hit:e+(routes>block_size?0:experts);
    priority[e]=my_price;
    tie[e]=my_tie;
    __syncthreads();
    int rank=0;
    for(int i=0;i<experts;i++)
        rank+=priority[i]>my_price || (priority[i]==my_price && tie[i]<my_tie);
    int dest=candidate && rank<slots?order[rank-hits]:0;
    bool admit=candidate && rank<slots && scores[e]>key[dest];
    // Monotone incoming and victim scores make accepted jobs a contiguous
    // prefix following the hits. Never defer a slot overwrite to after W2.
    bool bypass=candidate && !admit;
    int accepted=__syncthreads_count(admit);
    int single=__syncthreads_count(bypass && routes<=block_size);
    int multiple=__syncthreads_count(bypass && routes>block_size);
    if(!e){
        plan->active=hits+accepted;
        plan->hits=hits;
        if(policy.totals) {
            policy.totals[1]+=single;
            policy.totals[2]+=multiple;
        }
    }
    int tag=bypass?((1<<15)|e):((hot?hit:dest)*experts+e);
    plan->owner[e]=tag;
    plan->load[rank]=tag;
    if(e<slots) state[pitch+e]=old>=0 && active[old]?0:min(state[pitch+e]+1,1000000000);
    __syncthreads();
    if(admit) {
        state[dest]=e;
        state[pitch+dest]=0;
    }
    return rank;
}
