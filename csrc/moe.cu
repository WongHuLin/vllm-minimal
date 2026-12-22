// SPDX-License-Identifier: Apache-2.0
// Adapted from MoE Infer's invariant MoE launcher. Each route keeps its ID.
#define MARLIN_NAMESPACE_NAME mini_moe
#include "moe.h"
#include "common.h"
#include "align.cuh"
#include "ops.h"
#include "moe/moe_ops.h"

// Each missing expert is read once per matrix, even for a long prefill.
__global__ void fill_slots(const int4* host, int4* cache, const int* load, int stride,
                           const int* units, int num_units) {
    int tag = load[blockIdx.y];
    if (tag < 0) return;
    host += (tag % experts) * stride;
    // A unit holds 768 KiB of packed data, not a gate/up projection.
    constexpr int unit = 49152;  // int4 vectors
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += gridDim.x * blockDim.x) {
        int dst = (tag / experts) * stride + i;
        if (units) {
            int id = units[dst / unit];
            assert(static_cast<unsigned>(id) < num_units);
            dst = id * unit + i % unit;
        }
        cache[dst] = host[i];
    }
}

static const int4* mapped(const TorchTensor& host, int k, int n) {
    STD_TORCH_CHECK(host.device().is_cpu(), "Expected pinned host weights");
    check(host, host, ScalarType::Int, {experts, k, n});
    void* ptr;
    cuda_check(cudaHostGetDevicePointer(&ptr, const_cast<void*>(host.const_data_ptr()), 0));
    return static_cast<const int4*>(ptr);
}

TorchTensor experts_forward(const TorchTensor& x, TorchTensor& logits,
                            const TorchTensor& w13, const TorchTensor& s13,
                            const TorchTensor& w2, const TorchTensor& s2,
                            const std::optional<TorchTensor>& cpu13,
                            const std::optional<TorchTensor>& cpu2,
                            const std::optional<TorchTensor>& state,
                            const std::optional<TorchTensor>& arena) {
    const int m = x.size(0), n = m * 8;
    STD_TORCH_CHECK(m > 0 && m <= 16384, "Invalid MoE row count");
    check(x, x, ScalarType::Half, {m, 2048});
    check(logits, x, ScalarType::Half, {m, 128});
    const int slots = w13.size(0);
    STD_TORCH_CHECK(slots > 0 && slots <= experts && (slots == experts || state.has_value())
                    && cpu13.has_value() == state.has_value() && cpu2.has_value() == state.has_value()
                    && (!arena || state), "Invalid expert cache");
    const int pitch = state ? state->size(1) : slots;
    if (state) {
        STD_TORCH_CHECK(pitch >= slots && pitch <= experts, "Invalid state pitch");
        check(*state, x, ScalarType::Int, {2, pitch});
    }
    if (arena) {
        // The dynamic path passes unit IDs instead of per-layer weight banks.
        check(*arena, x, ScalarType::Int, {arena->size(0), 196608});
        check(w13, x, ScalarType::Int, {slots, 2});
        check(w2, x, ScalarType::Int, {slots, 1});
    } else {
        check(w13, x, ScalarType::Int, {slots, 128, 3072});
        check(w2, x, ScalarType::Int, {slots, 48, 4096});
    }
    check(s13, x, ScalarType::Half, {128, 16, 1536});
    check(s2, x, ScalarType::Half, {128, 6, 2048});
    DeviceGuard guard(x.get_device_index());
    auto stream = get_current_cuda_stream();
    auto host13 = state ? mapped(*cpu13, 128, 3072) : nullptr;
    auto host2 = state ? mapped(*cpu2, 48, 4096) : nullptr;
    auto make = [&](int a, int b, ScalarType type) {
        return torch::stable::empty({a, b}, type, std::nullopt, x.device());
    };
    auto weights = make(m, 8, ScalarType::Float);
    auto ids = make(m, 8, ScalarType::Int);
    auto indices = make(m, 8, ScalarType::Int);
    topk_softmax(weights, ids, indices, logits, true, std::nullopt, std::nullopt);

    const int capacity = n + 128 * 15;
    const int blocks = (capacity + 15) / 16;
    auto tmp = make(1, capacity + blocks + sizeof(Plan) / sizeof(int) + n + 128 * ((n + 255) / 256), ScalarType::Int);
    auto rows = tmp.mutable_data_ptr<int>();
    auto owners = rows + capacity;
    auto plan = reinterpret_cast<Plan*>(owners + blocks);

    constexpr auto fp16 = vllm::kFloat16.id();
    auto kernel = mini_moe::Marlin<fp16, vllm::kU4B8.id(), fp16, fp16,
                                   128, 1, 8, 4, false, 4, 8, false>;
    constexpr int smem = 16 * 16 + 4 * (16 * 64 * 2 + 64 * 128 / 2 + 128 * 2) + 128 * 2;
    auto gemm = [&](const TorchTensor& a, const TorchTensor& w, const TorchTensor& s, TorchTensor& y,
                    int width, int k, const int4* host, bool down) {
        auto bank = static_cast<int4*>((arena ? *arena : w).mutable_data_ptr());
        auto units = arena ? w.const_data_ptr<int>() : nullptr;
        int num_units = arena ? arena->size(0) : 0;
        int limit = state ? std::min(experts, n) : experts;
        for (int first = 0; first < limit; first += slots) {
            if (host) {
                dim3 grid(32, std::min(slots, limit - first));
                fill_slots<<<grid, 256, 0, stream>>>(host, bank, plan->load + first,
                                                    width * k / 32, units, num_units);
                cuda_check(cudaGetLastError());
            }
            kernel<<<144, 128, smem, stream>>>(
                static_cast<const int4*>(a.const_data_ptr()), bank, units, num_units,
                static_cast<int4*>(y.mutable_data_ptr()), nullptr, nullptr, nullptr,
                static_cast<const int4*>(s.const_data_ptr()), nullptr, nullptr,
                rows, owners, plan->begin + first / slots, weights.const_data_ptr<float>(), down ? 1 : 8, down,
                down ? n : m, width, k, nullptr, false, false, true);
            cuda_check(cudaGetLastError());
        }
    };
    auto gate_up = make(n, 1536, ScalarType::Half);
    auto act = make(n, 768, ScalarType::Half);
    auto routed = torch::stable::empty({m, 8, 2048}, ScalarType::Half, std::nullopt, x.device());
    auto y = make(m, 2048, ScalarType::Half);
    cuda_check(align_rows(stream, ids.const_data_ptr<int>(), n, rows, owners, plan,
                          reinterpret_cast<int*>(plan + 1), slots, state ? state->mutable_data_ptr<int>() : nullptr,
                          pitch));
    gemm(x, w13, s13, gate_up, 1536, 2048, host13, false);
    silu_and_mul(act, gate_up);
    gemm(act, w2, s2, routed, 2048, 768, host2, true);
    moe_sum(routed, y, std::nullopt, std::nullopt);
    return y;
}
