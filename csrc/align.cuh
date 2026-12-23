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

// Legacy policy 0. Heat belongs to a logical expert, never to a movable slot.
// Long prefill instead reuses slots in waves and does not train the decode EMA.
__device__ int plan_slots(int count, int routes, int slots, int* state, Plan* plan,
                          bool online) {
    __shared__ int freq[experts], resident[experts], key[experts], victims[experts];
    __shared__ float heat[experts];
    const int e = threadIdx.x;
    int old = e < slots ? state[e] : -1;
    freq[e] = count;
    resident[e] = -1;
    if (online) {
        heat[e] = 0.94f * __int_as_float(state[experts + e]) + float(count) / routes;
        state[experts + e] = __float_as_int(heat[e]);
    }
    __syncthreads();
    if (old >= 0) resident[old] = e;
    __syncthreads();
    int dest = resident[e];
    const int active = __syncthreads_count(count > 0);
    const int hits = __syncthreads_count(count && dest >= 0);
    // Active hits first, then misses (most routes first for online admission).
    key[e] = !count ? 2000000000 : dest >= 0 ? -1 : online ? routes - count : 0;
    __syncthreads();
    int rank = rank_key(key, e, experts);
    __syncthreads();
    const int width = online ? experts : slots;
    for (int first = 0; first < active && hits < active; first += width) {
        // Protect all hits in the first wave. Later waves can recycle completed rows.
        const bool eligible = e < slots && (old < 0 || first || !freq[old]);
        key[e] = !eligible ? 2000000000 : old < 0 ? -1 :
                 online ? __float_as_int(heat[old]) : freq[old];
        __syncthreads();
        if (eligible) victims[rank_key(key, e, slots)] = e;
        __syncthreads();
        if (count && dest < 0 && rank >= first && rank < first + slots) {
            int s = victims[rank - (first ? first : hits)];
            int owner = state[s];
            // A single route must justify replacing a warmer resident.
            if (!online || owner < 0 || count > 1 || heat[owner] <= heat[e] - 0.5f / routes)
                dest = s;
        }
        __syncthreads();
        if (count && rank >= first && rank < first + width && dest >= 0)
            state[dest] = e;
        __syncthreads();
        if (e < slots) old = state[e];
    }
    // Slot 128 is a read-only mapped host row. It never owns an arena unit.
    int tag = (dest < 0 ? experts : dest) * experts + e;
    plan->owner[e] = tag;
    plan->load[rank] = tag;
    if (!e) {
        plan->hits = hits;
        plan->active = active;
    }
    return rank;
}

// Counts become absolute starting positions for each (tile, expert).
__global__ void prefix_tiles(int* counts, int tiles, Plan* plan, int slots, int* state,
                             int routes, bool online, bool direct, int block_size) {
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
        assert(state[e] == e);
        plan->owner[e] = e * (experts + 1);
    } else {
        rank = plan_slots(total, routes, slots, state, plan, online);
    }
    __shared__ int offsets[experts];
    offsets[rank] = size;
    __syncthreads();
    int base, end;
    Scan(scratch).ExclusiveSum(offsets[e], base, end);
    __syncthreads();
    offsets[e] = base;
    const int width = online ? experts : slots;
    if (e % width == 0) plan->begin[e / width] = base;
    if (!e) plan->begin[(experts + width - 1) / width] = end;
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
    int dest = counts[blockIdx.x * experts + expert] + ranks[pos];
    sorted[dest] = pos;
    if (dest % block_size == 0)
        owners[dest / block_size] = plan->owner[expert];
}

cudaError_t align_rows(cudaStream_t stream, const int* ids, int n, int* sorted, int* owners,
                       Plan* plan, int* work, int slots, int* state,
                       bool online, bool direct, int block_size) {
    int tiles = (n + tile - 1) / tile;
    int* counts = work + n;
    count_tiles<<<tiles, tile, 0, stream>>>(ids, n, n + experts * (block_size - 1),
                                            sorted, work, counts);
    prefix_tiles<<<1, experts, 0, stream>>>(counts, tiles, plan, slots, state, n, online, direct, block_size);
    scatter_rows<<<tiles, tile, 0, stream>>>(ids, n, work, counts, sorted, owners, plan, block_size);
    return cudaGetLastError();
}
}  // namespace
