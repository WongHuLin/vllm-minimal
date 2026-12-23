// SPDX-License-Identifier: Apache-2.0
// Adapted from MoE Infer's invariant Marlin launcher. FP16, uint4b8, g128.
#define MARLIN_NAMESPACE_NAME mini_dense
#include "dense.h"
#include "common.h"
#include "norm.cuh"
#include "rope.cuh"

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
    const int smem = marlin_smem(rows);
    dim3 grid(n / 128, (m + rows - 1) / rows);
    kernel<<<grid, 128, smem, get_current_cuda_stream()>>>(
        static_cast<const int4*>(x.const_data_ptr()), static_cast<const int4*>(w.const_data_ptr()),
        static_cast<int4*>(y.mutable_data_ptr()), nullptr, nullptr, nullptr,
        static_cast<const int4*>(scales.const_data_ptr()), nullptr, nullptr,
        m, n, k, k, nullptr, false, false, true, smem);
    cuda_check(cudaGetLastError());
    return y;
}

// vLLM FP16 specializations for this model. Keep reduction widths fixed
// across batch sizes, including the strided Q/K views into the QKV output.
using Half = c10::Half;

TorchTensor rms_norm(const TorchTensor& x, const TorchTensor& weight, double eps) {
    const int d = x.size(-1);
    STD_TORCH_CHECK(x.numel() > 0, "Empty norm input");
    const int rows = x.numel() / d;
    check(weight, x, ScalarType::Half, {d});
    DeviceGuard guard(x.get_device_index());
    auto y = torch::stable::empty(x.sizes(), ScalarType::Half, std::nullopt, x.device());
    if (x.dim() == 2) {
        check(x, x, ScalarType::Half, {rows, 2048});
        vllm::rms_norm_kernel<Half, 8, 2, true><<<rows, 256, 0, get_current_cuda_stream()>>>(
            y.mutable_data_ptr<Half>(), x.const_data_ptr<Half>(), d, 0, 0, 0, 0,
            weight.const_data_ptr<Half>(), 0, eps, rows, d);
    } else {
        STD_TORCH_CHECK(x.dim() == 3 && d == 128 && x.stride(1) == d && x.stride(2) == 1 &&
                        x.stride(0) % 8 == 0 && x.scalar_type() == ScalarType::Half, "Invalid Q/K layout");
        vllm::rms_norm_kernel<Half, 8, 3, true><<<rows, 16, 0, get_current_cuda_stream()>>>(
            y.mutable_data_ptr<Half>(), x.const_data_ptr<Half>(), d, x.stride(0), 0, x.size(1), 0,
            weight.const_data_ptr<Half>(), 0, eps, rows, d);
    }
    cuda_check(cudaGetLastError());
    return y;
}

void fused_add_rms_norm(const TorchTensor& x, const TorchTensor& residual,
                        const TorchTensor& weight, double eps) {
    const int rows = x.size(0);
    check(x, x, ScalarType::Half, {rows, 2048});
    check(residual, x, ScalarType::Half, {rows, 2048});
    check(weight, x, ScalarType::Half, {2048});
    DeviceGuard guard(x.get_device_index());
    vllm::fused_add_rms_norm_kernel<Half, 8, true><<<rows, 256, 0, get_current_cuda_stream()>>>(
        x.mutable_data_ptr<Half>(), 2048, residual.mutable_data_ptr<Half>(),
        weight.const_data_ptr<Half>(), eps, rows, 2048, 2048);
    cuda_check(cudaGetLastError());
}

void rotary_embedding(const TorchTensor& pos, const TorchTensor& q,
                      const TorchTensor& k, const TorchTensor& cache) {
    const int rows = q.size(0);
    check(pos, q, ScalarType::Long, {rows});
    check(q, q, ScalarType::Half, {rows, 32, 128});
    check(k, q, ScalarType::Half, {rows, 4, 128});
    check(cache, q, ScalarType::Half, {cache.size(0), 128});
    DeviceGuard guard(q.get_device_index());
    vllm::rotary_embedding_kernel<Half, Half, true><<<rows, 512, 0, get_current_cuda_stream()>>>(
        pos.const_data_ptr<int64_t>(), q.mutable_data_ptr<Half>(), k.mutable_data_ptr<Half>(),
        cache.const_data_ptr<Half>(), 128, 4096, 512, 128, 32, 4, 128, 0, false);
    cuda_check(cudaGetLastError());
}

STABLE_TORCH_LIBRARY_FRAGMENT(vmini, m) {
    m.def("gptq_marlin_repack(Tensor w, SymInt k, SymInt n, int bits, bool a8) -> Tensor");
    m.def("linear(Tensor x, Tensor w, Tensor scales) -> Tensor");
    m.def("rms_norm(Tensor x, Tensor weight, float eps) -> Tensor");
    m.def("fused_add_rms_norm(Tensor! x, Tensor! residual, Tensor weight, float eps) -> ()");
    m.def("rotary_embedding(Tensor pos, Tensor! q, Tensor! k, Tensor cache) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(vmini, CUDA, m) {
    m.impl("linear", TORCH_BOX(&linear));
    m.impl("rms_norm", TORCH_BOX(&rms_norm));
    m.impl("fused_add_rms_norm", TORCH_BOX(&fused_add_rms_norm));
    m.impl("rotary_embedding", TORCH_BOX(&rotary_embedding));
}
