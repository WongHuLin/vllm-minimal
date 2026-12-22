// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include "torch_utils.h"
#include <torch/csrc/stable/library.h>

using TorchTensor = torch::stable::Tensor;
using torch::headeronly::ScalarType;
using torch::stable::accelerator::DeviceGuard;

inline void check(const TorchTensor& t, const TorchTensor& x, ScalarType dtype,
                  std::initializer_list<int64_t> shape) {
    STD_TORCH_CHECK(t.device() == x.device() && t.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(t.const_data_ptr()) % 16 == 0 &&
                    t.scalar_type() == dtype && t.dim() == shape.size() &&
                    std::equal(shape.begin(), shape.end(), t.sizes().begin()),
                    "Invalid vmini operand");
}

inline void cuda_check(cudaError_t err) {
    STD_TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

// SM86 INT4: reuse each weight tile across more rows in prefill.
// Keep the K tile and the four-stage reduction order fixed for all sizes.
inline int marlin_rows(int rows) {
    return rows >= 2048 ? 48 : rows >= 512 ? 32 : 16;
}

inline int marlin_smem(int rows) {
    return 4 * (rows * 64 * 2 + 64 * 128 / 2 + 128 * 2) + 128 * 2;
}
