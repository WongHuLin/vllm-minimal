// SPDX-License-Identifier: Apache-2.0
// Adapted from MoE Infer's invariant MoE launcher. Each route keeps its ID.
#define MARLIN_NAMESPACE_NAME mini_moe
#include "moe.h"
#include "common.h"
#include "align.cuh"
#include "ops.h"
#include "moe/moe_ops.h"

template<int M>
static auto expert_kernel() {
    constexpr auto fp16 = vllm::kFloat16.id();
    return mini_moe::Marlin<fp16, vllm::kU4B8.id(), fp16, fp16, 128, M, 8, 4, false, 4, 8, false>;
}

TorchTensor experts_forward(const TorchTensor& x, TorchTensor& logits,
                            const TorchTensor& w13, const TorchTensor& s13,
                            const TorchTensor& w2, const TorchTensor& s2) {
    const int m = x.size(0), n = m * 8;
    STD_TORCH_CHECK(m > 0 && m <= 16384, "Invalid MoE row count");
    check(x, x, ScalarType::Half, {m, 2048});
    check(logits, x, ScalarType::Half, {m, 128});
    check(w13, x, ScalarType::Int, {128, 128, 3072});
    check(w2, x, ScalarType::Int, {128, 48, 4096});
    check(s13, x, ScalarType::Half, {128, 16, 1536});
    check(s2, x, ScalarType::Half, {128, 6, 2048});
    DeviceGuard guard(x.get_device_index());
    auto stream = get_current_cuda_stream();
    auto make = [&](int a, int b, ScalarType type) {
        return torch::stable::empty({a, b}, type, std::nullopt, x.device());
    };
    auto weights = make(m, 8, ScalarType::Float);
    auto ids = make(m, 8, ScalarType::Int);
    auto indices = make(m, 8, ScalarType::Int);
    topk_softmax(weights, ids, indices, logits, true, std::nullopt, std::nullopt);

    const int block_size = marlin_rows(m);
    const int capacity = n + 128 * (block_size - 1);
    const int blocks = (capacity + block_size - 1) / block_size;
    auto tmp = make(1, capacity + blocks + 1 + n + 128 * ((n + 255) / 256), ScalarType::Int);
    auto rows = tmp.mutable_data_ptr<int>();
    auto owners = rows + capacity;
    auto padded = owners + blocks;
    cuda_check(align_rows(stream, ids.const_data_ptr<int>(), n, rows, owners, padded, padded + 1, block_size));

    auto kernel = block_size == 48 ? expert_kernel<3>()
                : block_size == 32 ? expert_kernel<2>() : expert_kernel<1>();
    const int smem = block_size * 16 + 4 * (block_size * 64 * 2 + 64 * 128 / 2 + 128 * 2) + 128 * 2;
    auto gemm = [&](const TorchTensor& a, const TorchTensor& w, const TorchTensor& s, TorchTensor& y,
                    int width, int k, bool down) {
        kernel<<<144, 128, smem, stream>>>(
            static_cast<const int4*>(a.const_data_ptr()), static_cast<const int4*>(w.const_data_ptr()),
            static_cast<int4*>(y.mutable_data_ptr()), nullptr, nullptr, nullptr,
            static_cast<const int4*>(s.const_data_ptr()), nullptr, nullptr,
            rows, owners, padded, weights.const_data_ptr<float>(), down ? 1 : 8, down,
            down ? n : m, width, k, nullptr, false, false, true);
        cuda_check(cudaGetLastError());
    };
    auto gate_up = make(n, 1536, ScalarType::Half);
    auto act = make(n, 768, ScalarType::Half);
    auto routed = torch::stable::empty({m, 8, 2048}, ScalarType::Half, std::nullopt, x.device());
    auto y = make(m, 2048, ScalarType::Half);
    gemm(x, w13, s13, gate_up, 1536, 2048, false);
    silu_and_mul(act, gate_up);
    gemm(act, w2, s2, routed, 2048, 768, true);
    moe_sum(routed, y, std::nullopt, std::nullopt);
    return y;
}
