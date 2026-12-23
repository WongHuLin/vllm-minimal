// SPDX-License-Identifier: Apache-2.0
// Adapted from MoE Infer's invariant MoE launcher. Each route keeps its ID.
#define MARLIN_NAMESPACE_NAME mini_moe
#include "moe.h"
#include "common.h"
#include "align.cuh"
#include "routing.cuh"
#include "sum.cuh"
#include "silu.cuh"
#include "cpu_bridge.cuh"
#include "decode.cuh"

// Each missing expert is read once per matrix, even for a long prefill.
__global__ void fill_slots(const int4* host, int4* cache, const Plan* plan, int first, int last,
                           int stride) {
    const int end = min(last, plan->active);
    for (int r = max(first, plan->hits) + blockIdx.y; r < end; r += gridDim.y) {
        int tag = plan->load[r];
        if (tag & (1 << 14)) continue;
        auto src = host + (tag % experts) * stride;
        auto dst = cache + (tag / experts) * stride;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += gridDim.x * blockDim.x)
            dst[i] = src[i];
    }
}

static const int4* mapped(const TorchTensor& host, const TorchTensor& w) {
    STD_TORCH_CHECK(host.device().is_cpu(), "Expected pinned host weights");
    check(host, host, ScalarType::Int, {experts, w.size(1), w.size(2)});
    void* ptr;
    cuda_check(cudaHostGetDevicePointer(&ptr, const_cast<void*>(host.const_data_ptr()), 0));
    return static_cast<const int4*>(ptr);
}

template<int M, bool MayRead>
static auto expert_kernel() {
    constexpr auto fp16 = vllm::kFloat16.id();
    return mini_moe::Marlin<fp16, vllm::kU4B8.id(), fp16, fp16, 128, M, 8, 4, false, 4, 8, false, MayRead>;
}

// Observe each logical route before select_misses marks CPU-only positions.
// Each request owns a private heat row. All writers publish the same step.
__global__ void observe(const int* ids, const int* starts, float* heat, int* last, int step) {
    int j = blockIdx.x, e = threadIdx.x;
    float h = heat[128*j + e];
    int seen = 0;
    for (int t = starts[j]; t < starts[j+1]; ++t) {
        int active = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) active |= ids[t*8+k] == e;
        h = __fadd_rn(__fmul_rn(h, 0.9170040432f), float(active));
        seen |= active;
    }
    if (seen) atomicExch(last + e, step);
    heat[128*j + e] = h;
}

struct Observe {
    const TorchTensor &starts, &heat, &last, &miss, &counters;
    int64_t step, layer;
};

TorchTensor experts_impl(const TorchTensor& x, const TorchTensor& logits,
                            const TorchTensor& w13, const TorchTensor& s13,
                            const TorchTensor& w2, const TorchTensor& s2,
                            const std::optional<TorchTensor>& cpu13,
                            const std::optional<TorchTensor>& cpu2,
                            const std::optional<TorchTensor>& state,
                            const Split* split, const Observe* observer) {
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
    if (split) split->validate(x);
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

    int *miss = nullptr, *counters = nullptr;
    float* active_heat = nullptr;
    int active_batch = 0;
    const bool decode = observer && m <= 32 && observer->starts.size(0) == m+1;
    if (observer) {
        const auto& o = *observer;
        int batch = o.starts.size(0)-1;
        STD_TORCH_CHECK(batch > 0 && batch <= 32 && o.layer >= 0 && o.layer < 48 &&
                        o.step >= 0 && o.step < o.miss.size(0), "invalid miss tracking indices");
        check(o.starts, x, ScalarType::Int, {batch+1});
        check(o.heat, x, ScalarType::Float, {48,batch,128});
        check(o.last, x, ScalarType::Int, {48,128});
        check(o.miss, x, ScalarType::Int, {o.miss.size(0),48});
        check(o.counters, x, ScalarType::Int, {6});
        active_batch = batch;
        active_heat = o.heat.mutable_data_ptr<float>() + o.layer*batch*128;
        if (!decode) observe<<<batch,128,0,stream>>>(ids.const_data_ptr<int>(), o.starts.const_data_ptr<int>(),
            o.heat.mutable_data_ptr<float>() + o.layer*batch*128, o.last.mutable_data_ptr<int>() + o.layer*128, o.step);
        cuda_check(cudaGetLastError());
        miss = o.miss.mutable_data_ptr<int>() + o.step*48 + o.layer;
        counters = o.counters.mutable_data_ptr<int>();
    }
    auto gate_up = make(n, 1536, ScalarType::Half);
    auto jobs = split ? make(1, 129 * 2, ScalarType::Int) : ids;
    auto list = static_cast<int2*>(jobs.mutable_data_ptr());
    if (decode) {
        auto compact = split ? compact_decode<true> : compact_decode<false>;
        compact<<<1, experts, 0, stream>>>(ids.const_data_ptr<int>(),m,slots,
            state->mutable_data_ptr<int>(),active_heat,
            observer->last.mutable_data_ptr<int>()+observer->layer*experts,
            observer->step,miss,counters,split?split->allow.const_data_ptr<int>():nullptr,
            split?split->limit:0,list,split?cpu->device:nullptr,rows,owners,plan);
        cuda_check(cudaGetLastError());
        if(split) {
            gather_inputs<<<split->limit,256,0,stream>>>(static_cast<const int4*>(x.const_data_ptr()),
                list,cpu->device,static_cast<int4*>(gate_up.mutable_data_ptr()));
            cuda_check(cudaGetLastError());
            cuda_check(cudaEventRecord(cpu->ready,stream));
        }
    } else if (split) split->submit(x, ids.mutable_data_ptr<int>(), state->const_data_ptr<int>(), slots, list,
                             static_cast<int4*>(gate_up.mutable_data_ptr()), miss, counters, active_heat, active_batch);
    const int smem = block_size * 16 + marlin_smem(block_size);
    const int limit = std::min(experts, n);
    auto kernel = observer
        ? (block_size == 48 ? expert_kernel<3, true>() : block_size == 32 ? expert_kernel<2, true>() : expert_kernel<1, true>())
        : (block_size == 48 ? expert_kernel<3, false>() : block_size == 32 ? expert_kernel<2, false>() : expert_kernel<1, false>());
    auto gemm = [&](const TorchTensor& a, const TorchTensor& w, const TorchTensor& s, TorchTensor& y,
                    int width, int k, const int4* host, bool down) {
        auto bank = static_cast<int4*>(w.mutable_data_ptr());
        for (int first = 0; first < limit; first += slots) {
            // All single-tile hybrid misses are fused or bypassed. Launch
            // a separate fill only when repeated tiles may reuse the weights.
            if (host && (!observer || m > 16)) {
                dim3 grid(32, std::min(8, slots));
                fill_slots<<<grid, 256, 0, stream>>>(host, bank, plan, first, first + slots, width * k / 32);
                cuda_check(cudaGetLastError());
            }
            kernel<<<144, 128, smem, stream>>>(
                static_cast<const int4*>(a.const_data_ptr()), bank, host,
                static_cast<int4*>(y.mutable_data_ptr()), nullptr, nullptr, nullptr,
                static_cast<const int4*>(s.const_data_ptr()), nullptr, nullptr,
                rows, owners, plan->begin + first / slots, weights.const_data_ptr<float>(), down ? 1 : 8, down,
                down ? n : m, width, k, nullptr, false, false, true);
            cuda_check(cudaGetLastError());
        }
    };
    auto act = make(n, 768, ScalarType::Half);
    auto routed = split ? split->entries : make(n, 2048, ScalarType::Half);
    auto y = make(m, 2048, ScalarType::Half);
    if (!decode) cuda_check(align_rows(stream, ids.const_data_ptr<int>(), n, rows, owners, plan,
                          reinterpret_cast<int*>(plan + 1), slots, state ? state->mutable_data_ptr<int>() : nullptr,
                          block_size, miss, split != nullptr, counters));
    gemm(x, w13, s13, gate_up, 1536, 2048, host13, false);
    using Half = c10::Half;
    using Pair = vllm::PackedTypeConverter<Half>::Type;
    vllm::act_and_mul_kernel<Half, Pair, vllm::silu_kernel<Half>, vllm::packed_silu_kernel<Pair>,
                             true, true, false><<<n, 768 / 8, 0, stream>>>(
        static_cast<Half*>(act.mutable_data_ptr()), static_cast<const Half*>(gate_up.const_data_ptr()),
        768, 0.f, 1.f, 0.f);
    cuda_check(cudaGetLastError());
    gemm(act, w2, s2, routed, 2048, 768, host2, true);
    if (split) split->finish(weights.const_data_ptr<float>(), list);
    vllm::moe::moe_sum_vec_kernel<Half, int, 8, false><<<m, 256, 0, stream>>>(
        static_cast<Half*>(y.mutable_data_ptr()), static_cast<const Half*>(routed.const_data_ptr()),
        m, 2048, 8 * 2048, 2048, nullptr, nullptr, 0, 0);
    cuda_check(cudaGetLastError());
    return y;
}

TorchTensor experts_forward(const TorchTensor& x, const TorchTensor& logits,
                            const TorchTensor& w13, const TorchTensor& s13,
                            const TorchTensor& w2, const TorchTensor& s2,
                            const std::optional<TorchTensor>& cpu13,
                            const std::optional<TorchTensor>& cpu2,
                            const std::optional<TorchTensor>& state) {
    return experts_impl(x, logits, w13, s13, w2, s2, cpu13, cpu2, state, nullptr, nullptr);
}

TorchTensor offline_forward(const TorchTensor& x, const TorchTensor& logits,
                            const TorchTensor& w13, const TorchTensor& s13,
                            const TorchTensor& w2, const TorchTensor& s2,
                            const TorchTensor& cpu13, const TorchTensor& cpu2,
                            const TorchTensor& state, const TorchTensor& starts,
                            const TorchTensor& heat, const TorchTensor& last, const TorchTensor& miss,
                            int64_t step, int64_t layer, const TorchTensor& packed, const TorchTensor& allow,
                            const TorchTensor& stats, const TorchTensor& counters) {
    Observe obs{starts, heat, last, miss, counters, step, layer};
    if (x.size(0) > 32 || x.size(0) < 16)
        return experts_impl(x, logits, w13, s13, w2, s2, cpu13, cpu2, state, nullptr, &obs);
    auto entries = torch::stable::empty({x.size(0)*8, 2048}, ScalarType::Half, std::nullopt, x.device());
    Split split{packed, allow, entries, stats, 12};
    return experts_impl(x, logits, w13, s13, w2, s2, cpu13, cpu2, state, &split, &obs);
}

STABLE_TORCH_LIBRARY_FRAGMENT(vmini, m) {
    m.def("moe_offline(Tensor x, Tensor logits, Tensor(a!) w13, Tensor s13, Tensor(b!) w2, Tensor s2, "
          "Tensor cpu13, Tensor cpu2, Tensor(c!) state, Tensor starts, Tensor(d!) heat, Tensor(e!) last, "
          "Tensor(f!) miss, int step, int layer, Tensor packed, Tensor allow, Tensor(g!) stats, Tensor(h!) counters) -> Tensor");
    m.def("cpu_open(Tensor anchor, int first, int sibling) -> ()");
    m.def("cpu_close(Tensor anchor) -> ()");
    m.def("moe(Tensor x, Tensor logits, Tensor(a!) w13, Tensor s13, Tensor(b!) w2, Tensor s2, Tensor? cpu13=None, Tensor? cpu2=None, Tensor(c!)? state=None) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(vmini, CUDA, m) {
    m.impl("cpu_open", TORCH_BOX(&cpu_open));
    m.impl("cpu_close", TORCH_BOX(&cpu_close));
    m.impl("moe_offline", TORCH_BOX(&offline_forward));
    m.impl("moe", TORCH_BOX(&experts_forward));
}
