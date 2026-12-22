// SPDX-License-Identifier: Apache-2.0
// Adapted from MoE Infer's invariant Marlin launcher. FP16, uint4b8, g128.
#define MARLIN_NAMESPACE_NAME mini_dense
#include "dense.h"
#include "common.h"

template<int M>
static auto dense_kernel() {
    constexpr auto fp16 = vllm::kFloat16.id();
    return mini_dense::Marlin<fp16, vllm::kU4B8.id(), fp16, fp16, 128, M, 8, 4, false, 4, 8, false>;
}

TorchTensor linear(const TorchTensor& x, const TorchTensor& w, const TorchTensor& scales) {
    const int m = x.size(0), k = x.size(1), n = scales.size(1);
    STD_TORCH_CHECK(m > 0 && ((k == 2048 && n == 5120) || (k == 4096 && n == 2048)),
                    "Expected QKV or output projection");
    check(x, x, ScalarType::Half, {m, k});
    check(w, x, ScalarType::Int, {k / 16, n * 2});
    check(scales, x, ScalarType::Half, {k / 128, n});
    DeviceGuard guard(x.get_device_index());
    auto y = torch::stable::empty({m, n}, ScalarType::Half, std::nullopt, x.device());
    const int rows = marlin_rows(m);
    auto kernel = rows == 48 ? dense_kernel<3>() : rows == 32 ? dense_kernel<2>() : dense_kernel<1>();
    const int smem = 4 * (rows * 64 * 2 + 64 * 128 / 2 + 128 * 2) + 128 * 2;
    dim3 grid(n / 128, (m + rows - 1) / rows);
    kernel<<<grid, 128, smem, get_current_cuda_stream()>>>(
        static_cast<const int4*>(x.const_data_ptr()), static_cast<const int4*>(w.const_data_ptr()),
        static_cast<int4*>(y.mutable_data_ptr()), nullptr, nullptr, nullptr,
        static_cast<const int4*>(scales.const_data_ptr()), nullptr, nullptr,
        m, n, k, k, nullptr, false, false, true, smem);
    cuda_check(cudaGetLastError());
    return y;
}
