// SPDX-License-Identifier: Apache-2.0
// Adapted from MoE Infer's invariant MoE launcher. Each route keeps its ID.
#define MARLIN_NAMESPACE_NAME mini_moe
#include "moe.h"
#include "common.h"
#include "align.cuh"
#include "routing.cuh"
#include "sum.cuh"
#include "silu.cuh"

// Each missing expert is read once per matrix, even for a long prefill.
__global__ void fill_slots(const int4* host, int4* cache, const int* load, int stride) {
    int tag = load[blockIdx.y];
    if (tag < 0) return;
    host += (tag % experts) * stride;
    cache += (tag / experts) * stride;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += gridDim.x * blockDim.x)
        cache[i] = host[i];
}

static const int4* mapped(const TorchTensor& host, const TorchTensor& w) {
    STD_TORCH_CHECK(host.device().is_cpu(), "Expected pinned host weights");
    check(host, host, ScalarType::Int, {experts, w.size(1), w.size(2)});
    void* ptr;
    cuda_check(cudaHostGetDevicePointer(&ptr, const_cast<void*>(host.const_data_ptr()), 0));
    return static_cast<const int4*>(ptr);
}

template<int M>
static auto expert_kernel() {
    constexpr auto fp16 = vllm::kFloat16.id();
    return mini_moe::Marlin<fp16, vllm::kU4B8.id(), fp16, fp16, 128, M, 8, 4, false, 4, 8, false>;
}

TorchTensor experts_forward(const TorchTensor& x, TorchTensor& logits,
                            const TorchTensor& w13, const TorchTensor& s13,
                            const TorchTensor& w2, const TorchTensor& s2,
                            const std::optional<TorchTensor>& cpu13,
                            const std::optional<TorchTensor>& cpu2,
                            const std::optional<TorchTensor>& state) {
    const int m = x.size(0), n = m * 8;
    STD_TORCH_CHECK(m > 0 && m <= 16384, "Invalid MoE row count");
    check(x, x, ScalarType::Half, {m, 2048});
    check(logits, x, ScalarType::Half, {m, 128});
    const int slots = w13.size(0);
    STD_TORCH_CHECK(slots > 0 && slots <= experts && state.has_value() == (slots < experts)
                    && cpu13.has_value() == state.has_value() && cpu2.has_value() == state.has_value(),
                    "Invalid expert cache");
    if (state) check(*state, x, ScalarType::Int, {2, slots});
    check(w13, x, ScalarType::Int, {slots, 128, 3072});
    check(w2, x, ScalarType::Int, {slots, 48, 4096});
    check(s13, x, ScalarType::Half, {128, 16, 1536});
    check(s2, x, ScalarType::Half, {128, 6, 2048});
    DeviceGuard guard(x.get_device_index());
    auto stream = get_current_cuda_stream();
    auto host13 = state ? mapped(*cpu13, w13) : nullptr;
    auto host2 = state ? mapped(*cpu2, w2) : nullptr;
    auto make = [&](int a, int b, ScalarType type) {
        return torch::stable::empty({a, b}, type, std::nullopt, x.device());
    };
    auto weights = make(m, 8, ScalarType::Float);
    auto ids = make(m, 8, ScalarType::Int);
    const int block_size = marlin_rows(m);
    const int capacity = n + experts * (block_size - 1);
    const int blocks = (capacity + block_size - 1) / block_size;
    auto tmp = make(1, capacity + blocks + sizeof(Plan) / sizeof(int) + n + experts * ((n + tile - 1) / tile), ScalarType::Int);
    auto rows = tmp.mutable_data_ptr<int>();
    auto owners = rows + capacity;
    auto plan = reinterpret_cast<Plan*>(owners + blocks);

    // The unused top-k source indices can share storage with the later row sort.
    vllm::moe::topkGatingLauncherHelper<128, 4, 32, 16, int, __half, vllm::moe::SCORING_SOFTMAX>(
        static_cast<const __half*>(logits.const_data_ptr()), nullptr, weights.mutable_data_ptr<float>(),
        ids.mutable_data_ptr<int>(), rows, m, 8, 0, 128, true, nullptr, 1.0, stream, nullptr);
    cuda_check(cudaGetLastError());

    auto kernel = block_size == 48 ? expert_kernel<3>()
                : block_size == 32 ? expert_kernel<2>() : expert_kernel<1>();
    const int smem = block_size * 16 + marlin_smem(block_size);
    auto gemm = [&](const TorchTensor& a, const TorchTensor& w, const TorchTensor& s, TorchTensor& y,
                    int width, int k, const int4* host, bool down) {
        int limit = state ? std::min(experts, n) : experts;
        for (int first = 0; first < limit; first += slots) {
            if (host) {
                dim3 grid(32, std::min(slots, limit - first));
                fill_slots<<<grid, 256, 0, stream>>>(host, static_cast<int4*>(w.mutable_data_ptr()),
                                                     plan->load + first, width * k / 32);
                cuda_check(cudaGetLastError());
            }
            kernel<<<144, 128, smem, stream>>>(
                static_cast<const int4*>(a.const_data_ptr()), static_cast<const int4*>(w.const_data_ptr()),
                static_cast<int4*>(y.mutable_data_ptr()), nullptr, nullptr, nullptr,
                static_cast<const int4*>(s.const_data_ptr()), nullptr, nullptr,
                rows, owners, plan->begin + first / slots, weights.const_data_ptr<float>(), down ? 1 : 8, down,
                down ? n : m, width, k, nullptr, false, false, true);
            cuda_check(cudaGetLastError());
        }
    };
    auto gate_up = make(n, 1536, ScalarType::Half);
    auto act = make(n, 768, ScalarType::Half);
    auto routed = make(n, 2048, ScalarType::Half);
    auto y = make(m, 2048, ScalarType::Half);
    cuda_check(align_rows(stream, ids.const_data_ptr<int>(), n, rows, owners, plan,
                          reinterpret_cast<int*>(plan + 1), slots, state ? state->mutable_data_ptr<int>() : nullptr, block_size));
    gemm(x, w13, s13, gate_up, 1536, 2048, host13, false);
    using Half = c10::Half;
    using Pair = vllm::PackedTypeConverter<Half>::Type;
    vllm::act_and_mul_kernel<Half, Pair, vllm::silu_kernel<Half>, vllm::packed_silu_kernel<Pair>,
                             true, true, false><<<n, 768 / 8, 0, stream>>>(
        static_cast<Half*>(act.mutable_data_ptr()), static_cast<const Half*>(gate_up.const_data_ptr()),
        768, 0.f, 1.f, 0.f);
    cuda_check(cudaGetLastError());
    gemm(act, w2, s2, routed, 2048, 768, host2, true);
    vllm::moe::moe_sum_vec_kernel<Half, int, 8, false><<<m, 256, 0, stream>>>(
        static_cast<Half*>(y.mutable_data_ptr()), static_cast<const Half*>(routed.const_data_ptr()),
        m, 2048, 8 * 2048, 2048, nullptr, nullptr, 0, 0);
    cuda_check(cudaGetLastError());
    return y;
}

STABLE_TORCH_LIBRARY_FRAGMENT(vmini, m) {
    m.def("moe(Tensor x, Tensor logits, Tensor(a!) w13, Tensor s13, Tensor(b!) w2, Tensor s2, Tensor? cpu13=None, Tensor? cpu2=None, Tensor(c!)? state=None) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(vmini, CUDA, m) {
    m.impl("moe", TORCH_BOX(&experts_forward));
}
