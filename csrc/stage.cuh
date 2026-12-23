// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace {
constexpr int unit_bytes = 768 * 1024;

__global__ void inject_delay(unsigned ns) {
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < ns);
}

// During DMA the published owner must not refer to the old contents.
// If enqueueing subsequently fails, the overwritten slots remain holes.
__global__ void invalidate(const Plan* plan, int* state) {
    int rank = plan->hits + threadIdx.x;
    if (rank < plan->active) state[plan->load[rank] / experts] = -1;
}

struct Stage {
    cudaStream_t transfer = nullptr;
    cudaEvent_t resident_done = nullptr;
    Plan plan;
    int units[3 * experts];

    ~Stage() {
        if (transfer) {
            // Includes the exception path. Keep partial transfers off recycled storage.
            cudaStreamSynchronize(transfer);
            cudaStreamDestroy(transfer);
            if (resident_done) cudaEventDestroy(resident_done);
        }
    }

    void describe(cudaStream_t stream, const Plan* src, const int* addresses,
                  int slots, int num_units) {
        cuda_check(cudaMemcpyAsync(&plan, src, sizeof(Plan), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaMemcpyAsync(units, addresses, slots * 3 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        STD_TORCH_CHECK(0 <= plan.hits && plan.hits <= plan.active && plan.active <= experts,
                        "Invalid MoE plan");
        // Each cold expert needs its own final slot. If the first wave has
        // no space for DMA, there is no resident window to overlap.
        if (plan.active - plan.hits > slots || plan.hits == slots ||
            plan.active == plan.hits) return;
        bool seen[experts] = {};
        for (int i = 0; i < plan.active; ++i) {
            unsigned slot = unsigned(plan.load[i]) / experts;
            // First wrap may reuse resident slots only after the resident event.
            bool wrap = i >= slots && i - slots < plan.hits &&
                        plan.load[i] / experts == plan.load[i - slots] / experts;
            STD_TORCH_CHECK(slot < unsigned(slots) && (wrap || !seen[slot]), "Aliased DMA destination");
            seen[slot] = true;
        }
        // Addresses are pool-owned. Reject a malformed scatter list before issuing H2D.
        for (int i = 0; i < slots * 3; ++i)
            STD_TORCH_CHECK(unsigned(units[i]) < unsigned(num_units), "Invalid DMA unit");
        int sorted[3 * experts];
        std::copy_n(units, slots * 3, sorted);
        std::sort(sorted, sorted + slots * 3);
        STD_TORCH_CHECK(std::adjacent_find(sorted, sorted + slots * 3) == sorted + slots * 3,
                        "Duplicate DMA unit");
        cuda_check(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
        if (plan.active > slots)
            cuda_check(cudaEventCreateWithFlags(&resident_done, cudaEventDisableTiming));
    }

    void enqueue(int rank, int part, int4* bank, const void* weights, int* ready) {
        int slot = plan.load[rank] / experts, e = plan.load[rank] % experts;
        int pieces = part ? 1 : 2;
        // Prefer one copy when W13 happens to be contiguous.
        auto dst = units + 3 * slot + 2 * part;
        const char* src = static_cast<const char*>(weights) + size_t(e) * pieces * unit_bytes;
        int count = pieces == 2 && dst[1] != dst[0] + 1 ? 2 : 1;
        for (int j = 0; j < count; ++j) {
            auto ptr = reinterpret_cast<char*>(bank) + size_t(dst[j]) * unit_bytes;
            cuda_check(cudaMemcpyAsync(ptr, src + j * unit_bytes, pieces / count * unit_bytes,
                                       cudaMemcpyHostToDevice, transfer));
        }
        // Default stream-memory-operation fence orders all preceding writes.
        auto flag = reinterpret_cast<CUdeviceptr>(ready + part * experts + e);
        STD_TORCH_CHECK(cuStreamWriteValue32(transfer, flag, 1, CU_STREAM_WRITE_VALUE_DEFAULT)
                        == CUDA_SUCCESS, "Could not publish expert readiness");
    }
};
}  // namespace
