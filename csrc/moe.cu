// SPDX-License-Identifier: Apache-2.0
// Adapted from MoE Infer's invariant MoE launcher. Each route keeps its ID.
#define MARLIN_NAMESPACE_NAME mini_moe
#include "moe.h"
#include "common.h"
#include "align.cuh"
#include "selection.cuh"
#include "routing.cuh"
#include "sum.cuh"
#include "silu.cuh"

// Each missing expert is read once per matrix, even for a long prefill.
__global__ void fill_slots(const int4* host, int4* cache, const Plan* plan, int first, int last,
                           int stride, const int* units, int num_units) {
    // Hits precede all misses in the plan. Bound the grid even when the
    // wave contains many experts, and stripe only actual misses over it.
    constexpr int unit = 49152;  // int4 vectors per 768 KiB
    const int end = min(last, plan->active);
    for (int r = max(first, plan->hits) + blockIdx.y; r < end; r += gridDim.y) {
        int tag = plan->load[r];
        auto src = host + (tag % experts) * stride;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += gridDim.x * blockDim.x) {
            int id = units[3 * (tag / experts) + i / unit];
            assert(static_cast<unsigned>(id) < num_units);
            cache[id * unit + i % unit] = src[i];
        }
    }
}

static const int4* mapped(const TorchTensor& host, int k, int n) {
    STD_TORCH_CHECK(host.device().is_cpu(), "Expected pinned host weights");
    check(host, host, ScalarType::Int, {experts, k, n});
    void* ptr;
    cuda_check(cudaHostGetDevicePointer(&ptr, const_cast<void*>(host.const_data_ptr()), 0));
    return static_cast<const int4*>(ptr);
}

template<int M, bool Flat>
static auto expert_kernel() {
    constexpr auto fp16 = vllm::kFloat16.id();
    return mini_moe::Marlin<fp16, vllm::kU4B8.id(), fp16, fp16, 128, M, 8, 4, false, 4, 8, false, Flat>;
}

template<int M>
static auto expert_kernel(bool flat) {
    return flat ? expert_kernel<M, true>() : expert_kernel<M, false>();
}

static TorchTensor experts_impl(const TorchTensor& x, const TorchTensor& logits,
                            const TorchTensor& cpu13, const TorchTensor& s13,
                            const TorchTensor& cpu2, const TorchTensor& s2,
                            const TorchTensor& addresses, const TorchTensor& state,
                            const TorchTensor& arena, bool direct,
                            const TorchTensor* starts, const TorchTensor* heat,
                            const TorchTensor* last, int64_t step) {
    const int m = x.size(0), n = m * 8;
    STD_TORCH_CHECK(m > 0 && m <= 16384, "Invalid MoE row count");
    check(x, x, ScalarType::Half, {m, 2048});
    check(logits, x, ScalarType::Half, {m, 128});
    const int slots = addresses.size(0), pitch = state.size(1);
    STD_TORCH_CHECK(slots > 0 && slots <= pitch && pitch <= experts, "Invalid expert slots");
    STD_TORCH_CHECK(!direct || slots == experts, "Incomplete resident bank");
    check(addresses, x, ScalarType::Int, {slots, 3});
    check(state, x, ScalarType::Int, {2, pitch});
    check(arena, x, ScalarType::Int, {arena.size(0), 196608});
    check(s13, x, ScalarType::Half, {128, 16, 1536});
    check(s2, x, ScalarType::Half, {128, 6, 2048});
    DeviceGuard guard(x.get_device_index());
    auto stream = get_current_cuda_stream();
    auto host13 = direct ? nullptr : mapped(cpu13, 128, 3072);
    auto host2 = direct ? nullptr : mapped(cpu2, 48, 4096);
    auto make = [&](int a, int b, ScalarType type) {
        return torch::stable::empty({a, b}, type, std::nullopt, x.device());
    };
    auto weights = make(m, 8, ScalarType::Float);
    auto ids = make(m, 8, ScalarType::Int);
    const int block_size = marlin_rows(m);
    const int capacity = n + experts * (block_size - 1);
    const int blocks = (capacity + block_size - 1) / block_size;
    const int work = n + experts * ((n + tile - 1) / tile);
    auto tmp = make(1, capacity + blocks + sizeof(Plan) / sizeof(int) + work, ScalarType::Int);
    auto rows = tmp.mutable_data_ptr<int>();
    auto owners = rows + capacity;
    auto plan = reinterpret_cast<Plan*>(owners + blocks);

    // The unused top-k source indices can share storage with the later row sort.
    vllm::moe::topkGatingLauncherHelper<128, 4, 32, 16, int, __half, vllm::moe::SCORING_SOFTMAX>(
        static_cast<const __half*>(logits.const_data_ptr()), nullptr, weights.mutable_data_ptr<float>(),
        ids.mutable_data_ptr<int>(), rows, m, 8, 0, 128, true, nullptr, 1.0, stream, nullptr);
    cuda_check(cudaGetLastError());

    const int smem = block_size * 16 + marlin_smem(block_size);
    auto bank = static_cast<int4*>(arena.mutable_data_ptr());
    const int num_units = arena.size(0), limit = std::min(experts, n);
    auto gemm = [&](const TorchTensor& a, const TorchTensor& s, TorchTensor& y,
                    int width, int k, const int4* host, bool down) {
        // W2 is one unit. Only untouched W13 banks guarantee adjacent units.
        const bool flat = direct || down;
        auto kernel = block_size == 48 ? expert_kernel<3>(flat)
                    : block_size == 32 ? expert_kernel<2>(flat) : expert_kernel<1>(flat);
        // Each slot contains two W13 unit IDs followed by one W2 unit ID.
        auto units = addresses.const_data_ptr<int>() + (down ? 2 : 0);
        for (int first = 0; first < limit; first += slots) {
            if (!direct) {
                dim3 grid(32, std::min(8, slots));
                fill_slots<<<grid, 256, 0, stream>>>(host, bank, plan, first, first + slots,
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
    auto routed = make(n, 2048, ScalarType::Half);
    auto y = make(m, 2048, ScalarType::Half);
    if (heat) {
        int batch = heat->size(0);
        STD_TORCH_CHECK(batch > 0 && batch <= m && step >= 0 && step < INT32_MAX, "Invalid V3 routing batch");
        check(*starts, x, ScalarType::Int, {batch + 1});
        check(*heat, x, ScalarType::Float, {batch, experts});
        check(*last, x, ScalarType::Int, {experts});
        update_heat<<<batch, experts, 0, stream>>>(ids.const_data_ptr<int>(), starts->const_data_ptr<int>(),
            m, heat->mutable_data_ptr<float>(), last->mutable_data_ptr<int>(), step);
        cuda_check(cudaGetLastError());
    }
    cuda_check(align_rows(stream, ids.const_data_ptr<int>(), n, rows, owners, plan,
                          reinterpret_cast<int*>(plan + 1), slots, state.mutable_data_ptr<int>(), pitch, direct, block_size));
    gemm(x, s13, gate_up, 1536, 2048, host13, false);
    using Half = c10::Half;
    using Pair = vllm::PackedTypeConverter<Half>::Type;
    vllm::act_and_mul_kernel<Half, Pair, vllm::silu_kernel<Half>, vllm::packed_silu_kernel<Pair>,
                             true, true, false><<<n, 768 / 8, 0, stream>>>(
        static_cast<Half*>(act.mutable_data_ptr()), static_cast<const Half*>(gate_up.const_data_ptr()),
        768, 0.f, 1.f, 0.f);
    cuda_check(cudaGetLastError());
    gemm(act, s2, routed, 2048, 768, host2, true);
    vllm::moe::moe_sum_vec_kernel<Half, int, 8, false><<<m, 256, 0, stream>>>(
        static_cast<Half*>(y.mutable_data_ptr()), static_cast<const Half*>(routed.const_data_ptr()),
        m, 2048, 8 * 2048, 2048, nullptr, nullptr, 0, 0);
    cuda_check(cudaGetLastError());
    return y;
}

TorchTensor experts_forward(const TorchTensor& x, const TorchTensor& logits,
                            const TorchTensor& cpu13, const TorchTensor& s13,
                            const TorchTensor& cpu2, const TorchTensor& s2,
                            const TorchTensor& addresses, const TorchTensor& state,
                            const TorchTensor& arena, bool direct) {
    return experts_impl(x, logits, cpu13, s13, cpu2, s2, addresses, state, arena, direct,
                        nullptr, nullptr, nullptr, 0);
}

TorchTensor tracked_forward(const TorchTensor& x, const TorchTensor& logits,
                            const TorchTensor& cpu13, const TorchTensor& s13,
                            const TorchTensor& cpu2, const TorchTensor& s2,
                            const TorchTensor& addresses, const TorchTensor& state,
                            const TorchTensor& arena, bool direct, const TorchTensor& starts,
                            const TorchTensor& heat, const TorchTensor& last, int64_t step) {
    return experts_impl(x, logits, cpu13, s13, cpu2, s2, addresses, state, arena, direct,
                        &starts, &heat, &last, step);
}

STABLE_TORCH_LIBRARY_FRAGMENT(vmini, m) {
    m.def("choose_layers(Tensor heat, Tensor last, Tensor state, Tensor(a!) device, Tensor(b!) host, "
          "Tensor slots, Tensor(c!) dest, int floor) -> ()");
    m.def("tracked_moe(Tensor x, Tensor logits, Tensor cpu13, Tensor s13, Tensor cpu2, Tensor s2, "
          "Tensor addresses, Tensor(a!) state, Tensor(b!) arena, bool direct, Tensor starts, "
          "Tensor(c!) heat, Tensor(d!) last, int step) -> Tensor");
    m.def("moe(Tensor x, Tensor logits, Tensor cpu13, Tensor s13, Tensor cpu2, Tensor s2, "
          "Tensor addresses, Tensor(a!) state, Tensor(b!) arena, bool direct=False) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(vmini, CUDA, m) {
    m.impl("choose_layers", TORCH_BOX(&choose_layers));
    m.impl("tracked_moe", TORCH_BOX(&tracked_forward));
    m.impl("moe", TORCH_BOX(&experts_forward));
}
