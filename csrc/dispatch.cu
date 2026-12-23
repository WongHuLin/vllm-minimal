// SPDX-License-Identifier: Apache-2.0
// Standalone planner. No cache writes, host barriers or cross-branch imports.
#include "common.h"
#include <cuda_runtime.h>
#include <climits>
#include <cub/block/block_scan.cuh>

namespace {
enum Path { Unused=-1, Resident, CPU, Read, Fused, Fill, DMA };
enum Cost { Launch, Expert, Route, Tile, ReadTile, FuseExtra, FillOne,
            DmaLaunch, DmaOne, CpuExpert, Join, CostCount };

struct Load {
    long long compute, resident, plain, saved, dma;
    int rows, active;
};
struct Plus {
    __device__ Load operator()(Load a, Load b) const {
        return {a.compute+b.compute, a.resident+b.resident, a.plain+b.plain, a.saved+b.saved,
                a.dma+b.dma, a.rows+b.rows, a.active+b.active};
    }
};
__global__ void plan_kernel(const int* ids, int routes, const int* kind, int tile, int temp_slots,
                            const int* cost, const int* cpu, int limit, int* result) {
    __shared__ int count[128], order[128], slots[128], rate[CostCount];
    using Scan = cub::BlockScan<Load,128>;
    __shared__ typename Scan::TempStorage scratch;
    __shared__ int sorted[128], others;
    __shared__ long long price[129];
    __shared__ bool stage[129];
    int t = threadIdx.x;
    if (!t) others = 0;
    count[t] = 0;
    slots[t] = kind[t];  // 0 hit, 1 no destination, 2 claimed refill
    assert(slots[t] >= 0 && slots[t] <= 2);
    if (t < CostCount) {
        rate[t] = cost[t];
        assert(rate[t] >= 0);
    }
    __syncthreads();
    for (int j = t; j < routes; j += blockDim.x) {
        int e = ids[j];
        assert(e >= 0 && e < 128);
        atomicAdd(count + e, 1);
    }
    __syncthreads();
    // CPU prefixes are whole, uncommitted experts, shortest first.
    // Remaining uncommitted experts compete for scratch in reverse order.
    bool available = slots[t] == 1 && count[t] > 0;
    int candidates = __syncthreads_count(available);
    if (available) {
        int rank = 0;
        for (int i = 0; i < 128; ++i)
            rank += slots[i] == 1 && count[i] &&
                    (count[i] < count[t] || (count[i] == count[t] && i < t));
        sorted[rank] = t;
        order[t] = rank;
    } else {
        // Only the prefix order matters. Suffix contributions are summed as integers.
        sorted[candidates + atomicAdd(&others,1)] = t;
        order[t] = -1;
    }
    __syncthreads();
    const int e = sorted[t], rows = count[e], r = order[e];
    int blocks = (rows + tile - 1) / tile;
    Load x{};
    if (rows) {
        x.active = 1;
        x.rows = rows;
        x.compute = rate[Expert] + 1LL*rows*rate[Route] + 1LL*blocks*rate[Tile];
        if (!slots[e]) x.resident = x.compute;
        else {
            x.plain = slots[e] == 1 ? 1LL*blocks*rate[ReadTile]
                       : blocks == 1 ? 1LL*rate[ReadTile] + rate[FuseExtra] : rate[FillOne];
            if (blocks > 1 && (slots[e] == 2 || r >= candidates-temp_slots) && x.plain > rate[DmaOne]) {
                x.saved = x.plain;
                x.dma = rate[DmaOne];
            }
        }
    }
    Load prefix, all;
    Scan(scratch).ExclusiveScan(x,prefix,Load{},Plus{},all);
    // Each lane removes a prefix from the same total, including its PCIe reads.
    // Only already resident compute can hide DMA.
    for (int k=t; k<=candidates; k+=128) {
        Load cut = k == 128 ? all : prefix;
        const int jobs = cut.rows;
        price[k] = LLONG_MAX;
        if (jobs > limit || (jobs && cpu[jobs] < 0)) continue;
        long long cpu_time = jobs ? cpu[jobs] + 1LL*k*rate[CpuExpert] : 0;
        long long gpu_time = all.compute - cut.compute + (all.active > k ? rate[Launch] : 0);
        long long plain = all.plain - cut.plain, transfer = all.dma - cut.dma;
        long long dma = rate[DmaLaunch] + plain - (all.saved - cut.saved)
                      + max(0LL, transfer - all.resident);
        stage[k] = transfer && dma < plain;
        price[k] = max(cpu_time, gpu_time + (stage[k] ? dma : plain)) + (jobs ? rate[Join] : 0);
    }
    __syncthreads();
    if (!t) {
        int best = 0;
        for (int i=1; i<=candidates; ++i) if (price[i]<price[best]) best=i;
        result[128] = best;
        result[129] = stage[best];
        result[130] = int(min(price[best], 2147483647LL));
    }
    __syncthreads();
    int path = !blocks ? Unused : !slots[e] ? Resident : slots[e] == 1 ?
               (r < result[128] ? CPU : Read) : blocks == 1 ? Fused : Fill;
    if (result[129] && x.dma && path != CPU) path = DMA;
    result[e] = path;
}
}  // namespace

TorchTensor plan_misses(const TorchTensor& ids, const TorchTensor& kind, const TorchTensor& cost,
                        const TorchTensor& cpu, int64_t temp_slots) {
    const int m = ids.size(0);
    STD_TORCH_CHECK(ids.device().is_cuda() && m > 0 && m <= 16384 &&
                    temp_slots >= 0 && temp_slots <= 128 && cpu.numel() >= 1 &&
                    cpu.numel() <= 129, "Invalid dispatch inputs");
    check(ids, ids, ScalarType::Int, {m,8});
    check(kind, ids, ScalarType::Int, {128});
    check(cost, ids, ScalarType::Int, {CostCount});
    check(cpu, ids, ScalarType::Int, {cpu.numel()});
    DeviceGuard guard(ids.get_device_index());
    auto plan = torch::stable::empty({131}, ScalarType::Int, std::nullopt, ids.device());
    plan_kernel<<<1, 128, 0, get_current_cuda_stream()>>>(
        ids.const_data_ptr<int>(), 8*m, kind.const_data_ptr<int>(), marlin_rows(m), temp_slots,
        cost.const_data_ptr<int>(), cpu.const_data_ptr<int>(), m <= 32 ? int(cpu.numel()-1) : 0,
        plan.mutable_data_ptr<int>());
    cuda_check(cudaGetLastError());
    return plan;
}

STABLE_TORCH_LIBRARY_FRAGMENT(vmini, m) {
    m.def("plan_misses(Tensor ids, Tensor kind, Tensor cost_ns, Tensor cpu_ns, int temp_slots) -> Tensor");
}
STABLE_TORCH_LIBRARY_IMPL(vmini, CUDA, m) {
    m.impl("plan_misses", TORCH_BOX(&plan_misses));
}
