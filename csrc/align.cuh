// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cstdint>

namespace {
constexpr int experts = 128;
constexpr int tile = 256;

// Rank each routing position within its expert in this tile. Warp counts are
// ordered by warp index; the match mask orders equal IDs within one warp.
__global__ void count_tiles(const int* ids, int n, int capacity, int* sorted,
                            int* owners, int* ranks, int* counts, int block_size) {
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

// Counts become absolute starting positions for each (tile, expert).
__global__ void prefix_tiles(int* counts, int tiles, int* padded, int block_size) {
    using Scan = cub::BlockScan<int, experts>;
    __shared__ typename Scan::TempStorage scratch;
    int total = 0;
    for (int i = 0; i < tiles; ++i) {
        int& entry = counts[i * experts + threadIdx.x];
        int count = entry;
        entry = total;
        total += count;
    }
    int base, end;
    Scan(scratch).ExclusiveSum((total + block_size - 1) / block_size * block_size, base, end);
    if (threadIdx.x == 0)
        *padded = end;
    for (int i = 0; i < tiles; ++i)
        counts[i * experts + threadIdx.x] += base;
}

__global__ void scatter_rows(const int* ids, int n, const int* ranks, const int* counts,
                             int* sorted, int* owners, int block_size) {
    int pos = blockIdx.x * tile + threadIdx.x;
    if (pos >= n) return;
    int expert = static_cast<int>(ids[pos]);
    int dest = counts[blockIdx.x * experts + expert] + ranks[pos];
    sorted[dest] = pos;
    if (dest % block_size == 0)
        owners[dest / block_size] = expert;
}

cudaError_t align_rows(cudaStream_t stream, const int* ids, int n, int* sorted, int* owners,
                       int* padded, int* work, int block_size) {
    int tiles = (n + tile - 1) / tile;
    int* counts = work + n;
    count_tiles<<<tiles, tile, 0, stream>>>(ids, n, n + experts * (block_size - 1),
                                            sorted, owners, work, counts, block_size);
    prefix_tiles<<<1, experts, 0, stream>>>(counts, tiles, padded, block_size);
    scatter_rows<<<tiles, tile, 0, stream>>>(ids, n, work, counts, sorted, owners, block_size);
    return cudaGetLastError();
}
}  // namespace
