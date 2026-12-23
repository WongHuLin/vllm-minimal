// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>

namespace {
constexpr int experts = 128;
constexpr int tile = 256;

// Rank each routing position within its expert in this tile. Warp counts are
// ordered by warp index; the match mask orders equal IDs within one warp.
__global__ void count_tiles(const int* ids, int n, int capacity, int* sorted,
                            int* ranks, int* counts) {
    __shared__ int hist[tile / 32][experts + 1];
    int t = threadIdx.x;
    int pos = blockIdx.x * tile + t;
    for (int i = t; i < (tile / 32) * (experts + 1); i += tile)
        hist[i / (experts + 1)][i % (experts + 1)] = 0;
    for (int i = pos; i < capacity; i += gridDim.x * tile)
        sorted[i] = n;
    __syncthreads();
    int expert = pos < n ? ids[pos] : experts;
    int lane = t % 32;
    unsigned mask = __match_any_sync(0xffffffffu, expert);
    if (lane == __ffs(mask) - 1)
        hist[t / 32][expert] = __popc(mask);
    __syncthreads();
    if (t < experts) {
        int count = 0;
        for (int w = 0; w < tile / 32; ++w) {
            int next = hist[w][t];
            hist[w][t] = count;
            count += next;
        }
        counts[blockIdx.x * experts + t] = count;
    }
    __syncthreads();
    if (pos < n)
        ranks[pos] = hist[t / 32][expert] + __popc(mask & ((1u << lane) - 1u));
}

// One entry per logical expert, with wave boundaries in padded row units.
struct Plan {
    int begin[experts + 1], owner[experts], load[experts];
    int hits, active;
};

__device__ int rank_key(const int* keys, int i, int count) {
    int rank = 0;
    for (int j = 0; j < count; ++j)
        rank += keys[j] < keys[i] || (keys[j] == keys[i] && j < i);
    return rank;
}

#include "ema.cuh"

// Order hits by logical slot, then misses by ID. List slots in the same
// hit order followed by inactive slots (oldest first). Reuse this list
// cyclically only after a complete wave has consumed the previous weights.
__device__ int plan_slots(int size, int slots, int* state, Plan* plan,
                          int pitch, int routes, int block_size) {
    __shared__ int active[experts], resident[experts], key[experts], order[experts];
    int e = threadIdx.x;
    active[e] = size != 0;
    resident[e] = -1;
    int total = __syncthreads_count(size != 0);
    int id = e < slots ? state[e] : 0;
    // A returned KV slot has no valid weights until its first fill.
    if (e < slots && id >= 0) resident[id] = e;
    __syncthreads();
    int age = e < slots ? min(state[pitch + e] + 1, 1000000000) : 0;
    key[e] = id < 0 ? -1000000001 : active[id] ? -1000000002 : -age;
    __syncthreads();
    if (e < slots) order[rank_key(key, e, slots)] = e;
    __syncthreads();
    int hit = resident[e];
    bool single = (hit < 0 && routes == 1 && total > slots);
    key[e] = !size ? 3 * experts : hit >= 0 ? hit : (single ? 2 : 1) * experts + e;
    int hits = __syncthreads_count(size && hit >= 0);
    int rank = rank_key(key, e, experts);
    bool bypass = single && rank >= slots;
    total -= __syncthreads_count(bypass);
    if (!e) {
        plan->hits = hits;
        plan->active = total;
    }
    int slot = order[rank % slots];
    int tag = slot * experts + e;
    if (bypass) tag = (1 << 15) | e;
    else if (hit < 0 && size == block_size && slots < experts) tag |= 1 << 14;
    plan->owner[e] = tag;
    plan->load[rank] = tag;
    if (e < slots) state[pitch + e] = age;
    __syncthreads();
    // Only the last expert assigned to each slot remains cached.
    if (size && !bypass && rank + slots >= total) {
        state[slot] = e;
        state[pitch + slot] = 0;
    }
    return rank;
}

// Counts become absolute starting positions for each (tile, expert).
__global__ void prefix_tiles(int* counts, int tiles, Plan* plan, int slots, int* state,
                             int pitch, bool direct, int block_size, int* miss, bool split, int* counters, ready::Route route, Scores policy) {
    using Scan = cub::BlockScan<int, experts>;
    __shared__ typename Scan::TempStorage scratch;
    int total = 0;
    for (int i = 0; i < tiles; ++i) {
        int& entry = counts[i * experts + threadIdx.x];
        int count = entry;
        entry = total;
        total += count;
    }
    int e = threadIdx.x;
    int size = (total + block_size - 1) / block_size * block_size;
    int rank = e;
    if (direct) {
        // Identity residency still needs the ages for a later KV loan.
        assert(state[e] == e);
        state[pitch + e] = size ? 0 : min(state[pitch + e] + 1, 1000000000);
        plan->owner[e] = e * (experts + 1);
    } else {
        rank = policy.ema ? plan_ema(total,slots,state,plan,pitch,block_size,policy.sum(e),policy)
                          : plan_slots(size, slots, state, plan, pitch, total, block_size);
    }
    __shared__ int offsets[experts];
    offsets[rank] = size;
    __syncthreads();
    int base, end;
    Scan(scratch).ExclusiveSum(offsets[e], base, end);
    __syncthreads();
    int via_host = __syncthreads_count(!direct && size && (plan->owner[e] & (1 << 15)));
    int fused = __syncthreads_count(!direct && size && (plan->owner[e] & (1 << 14)));
    int logical=__syncthreads_count(total>0);
    if (!e && miss) {
        if (policy.totals) policy.totals[0]+=logical+(split ? *miss:0);
        counters[4] += via_host;
        counters[5] += fused;
        const int gpu_misses = direct ? 0 : plan->active - plan->hits;
        *miss = gpu_misses + via_host + (split ? *miss : 0);
    }
    if (route.packet) {
        plan->owner[e]=route.publish(rank,plan->owner[e],plan->hits,plan->active,slots);
    }
    offsets[e] = base;
    if (route.packet) {
        if (!e) {plan->begin[0]=0;plan->begin[1]=end;}
    } else if (e % slots == 0) plan->begin[e / slots] = base;
    if (!e) plan->begin[(experts + slots - 1) / slots] = end;
    __syncthreads();
    base = offsets[rank];
    for (int i = 0; i < tiles; ++i)
        counts[i * experts + threadIdx.x] += base;
}

__global__ void scatter_rows(const int* ids, int n, const int* ranks, const int* counts,
                             int* sorted, int* owners, const Plan* plan, int block_size) {
    int pos = blockIdx.x * tile + threadIdx.x;
    if (pos >= n) return;
    int expert = ids[pos];
    if (expert == experts) return; // CPU job, joined at pos after W2.
    int dest = counts[blockIdx.x * experts + expert] + ranks[pos];
    sorted[dest] = pos;
    if (dest % block_size == 0)
        owners[dest / block_size] = plan->owner[expert];
}

cudaError_t align_rows(cudaStream_t stream, const int* ids, int n, int* sorted, int* owners,
                       Plan* plan, int* work, int slots, int* state,
                       int pitch, bool direct, int block_size, int* miss, bool split, int* counters, ready::Route route, Scores policy) {
    int tiles = (n + tile - 1) / tile;
    int* counts = work + n;
    count_tiles<<<tiles, tile, 0, stream>>>(ids, n, n + experts * (block_size - 1),
                                            sorted, work, counts);
    prefix_tiles<<<1, experts, 0, stream>>>(counts, tiles, plan, slots, state, pitch, direct, block_size, miss, split, counters, route, policy);
    scatter_rows<<<tiles, tile, 0, stream>>>(ids, n, work, counts, sorted, owners, plan, block_size);
    return cudaGetLastError();
}
}  // namespace
