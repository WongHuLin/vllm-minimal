// SPDX-License-Identifier: Apache-2.0
// vLLM FA2 varlen forward, FP16 hdim128, paged KV and one split.
#include "flash.h"
#include "flash_fwd_kernel.h"
#include "common.h"
#include "kv.cuh"
#include <torch/csrc/stable/ops.h>

using Traits = Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, cutlass::half_t>;
using Params = flash::Flash_fwd_params;

template<bool Causal>
__global__ void paged_attention(__grid_constant__ const Params params) {
    flash::compute_attn_splitkv<Traits, Causal, false, false, false, true, false, false, false>(params);
}

// Up to eight tokens × eight Q heads share one KV head in a single M tile.
__global__ void verification_attention(__grid_constant__ const Params params) {
    flash::compute_attn_1rowblock_splitkv<Traits, true, false, false, false, true, false, false, false, 8>(
        params, blockIdx.y, blockIdx.z, 0, 0, 1);
}

TorchTensor attention(TorchTensor& q, TorchTensor& k, TorchTensor& v, TorchTensor& kv,
                      TorchTensor& slots, TorchTensor& starts, TorchTensor& lengths,
                      TorchTensor& pages, int64_t max_q, bool verify) {
    const int batch = lengths.size(0), rows = q.size(0), blocks = kv.size(0) * 48;
    const int stride = pages.size(1);
    STD_TORCH_CHECK(batch > 0 && batch <= rows && max_q > 0 && max_q <= rows &&
                    stride > 0 && blocks >= stride, "Invalid attention layout");
    check(q, q, ScalarType::Half, {rows, 32, 128});
    // Each 768 KiB unit contains 24 consecutive K pages followed by V.
    // Block IDs are in 16 KiB strides and address only the K half.
    check(kv, q, ScalarType::Half, {kv.size(0), 2, 24, 16, 4, 128});
    check(pages, q, ScalarType::Int, {batch, stride});
    check(starts, q, ScalarType::Int, {batch + 1});
    check(lengths, q, ScalarType::Int, {batch});
    check(k, q, ScalarType::Half, {rows, 4, 128});
    // V is a strided view of the QKV projection.
    STD_TORCH_CHECK(v.device() == q.device() && v.scalar_type() == ScalarType::Half &&
                    k.sizes() == v.sizes() && v.stride(1) == 128 && v.stride(2) == 1 &&
                    slots.device() == q.device() && slots.scalar_type() == ScalarType::Long &&
                    slots.is_contiguous() && slots.numel() == rows, "Invalid KV inputs");
    DeviceGuard guard(q.get_device_index());
    auto y = torch::stable::empty(q.sizes(), ScalarType::Half, std::nullopt, q.device());
    auto lse = torch::stable::empty({32, rows}, ScalarType::Float, std::nullopt, q.device());

    Params p{};
    p.q_ptr = q.mutable_data_ptr();
    p.o_ptr = y.mutable_data_ptr();
    p.k_ptr = kv.mutable_data_ptr();
    p.v_ptr = static_cast<char*>(p.k_ptr) + kv.stride(1) * sizeof(half);
    p.q_row_stride = p.o_row_stride = 32 * 128;
    p.k_row_stride = p.v_row_stride = 4 * 128;
    p.k_batch_stride = p.v_batch_stride = kv.stride(2);
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 128;
    p.b = batch;
    p.h = 32;
    p.h_k = 4;
    p.h_h_k_ratio = 8;
    p.d = p.d_rounded = 128;
    p.seqlen_q = max_q;
    p.seqlen_k = stride * 16;
    p.seqlen_q_rounded = (max_q + 127) / 128 * 128;
    p.seqlen_k_rounded = (p.seqlen_k + 127) / 128 * 128;
    p.total_q = rows;
    p.cu_seqlens_q = starts.mutable_data_ptr<int>();
    p.seqused_k = lengths.mutable_data_ptr<int>();
    p.is_seqlens_k_cumulative = true;
    p.softmax_lse_ptr = lse.mutable_data_ptr();
    p.unpadded_lse = true;
    p.scale_softmax = float(1.0 / std::sqrt(128.0));
    p.scale_softmax_log2 = p.scale_softmax * M_LOG2E;
    p.p_dropout = p.rp_dropout = 1.f;
    p.p_dropout_in_uint8_t = 255;
    p.scale_softmax_rp_dropout = p.scale_softmax;
    p.is_causal = true;
    p.window_size_left = p.seqlen_k;
    p.window_size_right = 0;
    p.block_table = pages.mutable_data_ptr<int>();
    p.block_table_batch_stride = stride;
    p.page_block_size = 16;
    p.num_splits = 1;
    // FP16 K/V writes use the original auto-cache kernel, without quantization scales.
    vllm::reshape_and_cache_flash_kernel<uint16_t, uint16_t, vllm::Fp8KVCacheDataType::kAuto>
        <<<rows, 512, 0, get_current_cuda_stream()>>>(
            static_cast<const uint16_t*>(k.const_data_ptr()), static_cast<const uint16_t*>(v.const_data_ptr()),
            static_cast<uint16_t*>(p.k_ptr), static_cast<uint16_t*>(p.v_ptr), slots.const_data_ptr<int64_t>(),
            kv.stride(2), kv.stride(3), kv.stride(4), k.stride(0), v.stride(0), 4, 128, 16, nullptr, nullptr, 0);
    cuda_check(cudaGetLastError());
    static_assert(Traits::kSmemSize <= 48 * 1024, "Larger tiles require shared memory opt-in");
    if (max_q == 1 && rows == batch) {
        // All eight Q heads see the same prefix, including the just-written KV.
        // View [batch, 4, 8, 128] as [batch, 8, 4, 128] without a transpose.
        p.cu_seqlens_q = nullptr;
        p.q_batch_stride = p.o_batch_stride = 32 * 128;
        p.q_row_stride = p.o_row_stride = 128;
        p.q_head_stride = p.o_head_stride = 8 * 128;
        p.h = 4;
        p.h_h_k_ratio = 1;
        p.seqlen_q = 8;
        p.total_q = batch * 8;
        p.unpadded_lse = false;
        p.is_causal = false;
        paged_attention<false><<<dim3(1, batch, 4), Traits::kNThreads, Traits::kSmemSize, get_current_cuda_stream()>>>(p);
    } else if (verify && max_q >= 2 && max_q <= 8 && batch <= 32 && rows <= batch * max_q) {
        // Keep token offsets and strides. The grouped tile addresses Q and O
        // directly. The causal mask advances once per token (row / 8).
        p.h = 4;
        p.h_h_k_ratio = 1;
        p.q_head_stride = p.o_head_stride = 8 * 128;
        verification_attention<<<dim3(1, batch, 4), Traits::kNThreads, Traits::kSmemSize, get_current_cuda_stream()>>>(p);
    } else {
        dim3 grid((max_q + 63) / 64, batch, 32);
        paged_attention<true><<<grid, Traits::kNThreads, Traits::kSmemSize, get_current_cuda_stream()>>>(p);
    }
    cuda_check(cudaGetLastError());
    return y;
}

STABLE_TORCH_LIBRARY_FRAGMENT(vmini, m) {
    m.def("attention(Tensor q, Tensor k, Tensor v, Tensor! kv, Tensor slots, Tensor starts, Tensor lengths, Tensor pages, int max_q, bool verify=False) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(vmini, CUDA, m) {
    m.impl("attention", TORCH_BOX(&attention));
}
