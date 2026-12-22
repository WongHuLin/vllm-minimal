// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cstdint>

namespace {
constexpr int experts = 128;
constexpr int tile = 256;
constexpr int block_size = 16;

// Rank each routing position within its expert in this tile. Warp counts are
// ordered by warp index; the match mask orders equal IDs within one warp.
__global__ void count_tiles(const int* ids, int n, int capacity, int* sorted,
                            int* owners, int* ranks, int* counts) {
    __shared__ int hist[tile / 32][experts + 1];
    int t = threadIdx.x;
    int pos = blockIdx.x * tile + t;
    for (int i = t; i < (tile / 32) * (experts + 1); i += tile)
        hist[i / (experts + 1)][i % (experts + 1)] = 0;
    for (int i = pos; i < capacity; i += gridDim.x * tile)
        sorted[i] = n;
    if (pos < (capacity + block_size - 1) / block_size)
        owners[pos] = -1;
    __syncthreads();
    int expert = pos < n ? static_cast<int>(ids[pos]) : experts;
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
};

__device__ int rank_key(const int* keys, int i, int count) {
    int rank = 0;
    for (int j = 0; j < count; ++j)
        rank += keys[j] < keys[i] || (keys[j] == keys[i] && j < i);
    return rank;
}

// Order hits by logical slot, then misses by ID. List slots in the same
// hit order followed by inactive slots (oldest first). Reuse this list
// cyclically only after a complete wave has consumed the previous weights.
__device__ int plan_slots(int size, int slots, int* state, Plan* plan,
                          const int* physical, int capacity) {
    __shared__ int active[experts], resident[experts], key[experts], order[experts];
    int e = threadIdx.x;
    active[e] = size != 0;
    resident[e] = -1;
    __syncthreads();
    int id = e < slots ? state[e] : 0;
    // A returned KV slot has no valid weights until its first fill.
    if (e < slots && id >= 0) resident[id] = e;
    __syncthreads();
    int age = e < slots ? min(state[slots + e] + 1, 1000000000) : 0;
    key[e] = id < 0 ? -1000000001 : active[id] ? -1000000002 : -age;
    __syncthreads();
    if (e < slots) order[rank_key(key, e, slots)] = e;
    __syncthreads();
    int hit = resident[e];
    key[e] = !size ? 2 * experts : hit >= 0 ? hit : experts + e;
    __syncthreads();
    int rank = rank_key(key, e, experts);
    __shared__ int used[experts];
    used[rank] = size;
    int slot = order[rank % slots];
    // State and LRU order use logical slots. Both Marlin and miss fills
    // consume this same physical address, while scales use expert e.
    int bank = physical ? physical[slot] : slot;
    assert(static_cast<unsigned>(bank) < capacity);
    int tag = bank * experts + e;
    plan->owner[e] = tag;
    plan->load[rank] = size && hit < 0 ? tag : -1;
    if (e < slots) state[slots + e] = age;
    __syncthreads();
    // Only the last expert assigned to each slot remains cached.
    if (size && (rank + slots >= experts || !used[rank + slots])) {
        state[slot] = e;
        state[slots + slot] = 0;
    }
    return rank;
}

// Counts become absolute starting positions for each (tile, expert).
__global__ void prefix_tiles(int* counts, int tiles, Plan* plan, int slots, int* state,
                             const int* physical, int capacity) {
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
    int rank = state ? plan_slots(size, slots, state, plan, physical, capacity) : e;
    __shared__ int offsets[experts];
    offsets[rank] = size;
    __syncthreads();
    int base, end;
    Scan(scratch).ExclusiveSum(offsets[e], base, end);
    __syncthreads();
    offsets[e] = base;
    if (e % slots == 0) plan->begin[e / slots] = base;
    if (!e) plan->begin[(experts + slots - 1) / slots] = end;
    __syncthreads();
    base = offsets[rank];
    for (int i = 0; i < tiles; ++i)
        counts[i * experts + threadIdx.x] += base;
}

__global__ void scatter_rows(const int* ids, int n, const int* ranks, const int* counts,
                             int* sorted, int* owners, const Plan* plan) {
    int pos = blockIdx.x * tile + threadIdx.x;
    if (pos >= n) return;
    int expert = static_cast<int>(ids[pos]);
    int dest = counts[blockIdx.x * experts + expert] + ranks[pos];
    sorted[dest] = pos;
    if (dest % block_size == 0)
        owners[dest / block_size] = plan ? plan->owner[expert] : expert * 129;
}

cudaError_t align_rows(cudaStream_t stream, const int* ids, int n, int* sorted, int* owners,
                       Plan* plan, int* work, int slots, int* state,
                       const int* physical, int capacity) {
    int tiles = (n + tile - 1) / tile;
    int* counts = work + n;
    count_tiles<<<tiles, tile, 0, stream>>>(ids, n, n + experts * (block_size - 1),
                                            sorted, owners, work, counts);
    prefix_tiles<<<1, experts, 0, stream>>>(counts, tiles, plan, slots, state, physical, capacity);
    scatter_rows<<<tiles, tile, 0, stream>>>(ids, n, work, counts, sorted, owners, state ? plan : nullptr);
    return cudaGetLastError();
}
}  // namespace
