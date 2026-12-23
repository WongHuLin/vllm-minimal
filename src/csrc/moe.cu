// SPDX-License-Identifier: Apache-2.0
// Adapted from MoE Infer's invariant MoE launcher. Each route keeps its ID.
#define MARLIN_NAMESPACE_NAME mini_moe
#include "ready.cuh"
#include "moe.h"
#include "common.h"
#include "align.cuh"
#include "routing.cuh"
#include "sum.cuh"
#include "silu.cuh"
#include "cpu_bridge.cuh"
#include "decode.cuh"
#include "stage.cuh"

// Each missing expert is read once per matrix, even for a long prefill.
__global__ void fill_slots(const int4* host, int4* cache, const Plan* plan, int first, int last,
                           int stride, const int* units, int num_units) {
    // Hits precede all misses in the plan. Bound the grid even when the
    // wave contains many experts, and stripe only actual misses over it.
    constexpr int unit = 49152;  // int4 vectors per 768 KiB
    const int end = min(last, plan->active);
    for (int r = max(first, plan->hits) + blockIdx.y; r < end; r += gridDim.y) {
        int tag = plan->load[r];
        if (tag & (1 << 14)) continue;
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

template<int M, bool Flat, bool MayRead=true, bool Profile=false>
static auto expert_kernel() {
    constexpr auto fp16 = vllm::kFloat16.id();
    return mini_moe::Marlin<fp16, vllm::kU4B8.id(), fp16, fp16, 128, M, 8, 4, false, 4, 8, false, Flat, MayRead, Profile>;
}

template<int M, bool Profile=false>
static auto expert_kernel(bool flat, bool hot) {
    if constexpr (M==1) {
        if (hot) return flat ? expert_kernel<M, true, false, Profile>() : expert_kernel<M, false, false, Profile>();
    }
    return flat ? expert_kernel<M, true,true,Profile>() : expert_kernel<M, false,true,Profile>();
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
    bool dma;
    long long *trace,*host_trace;
    const float* live;
    const int* index;
    int rows;
    bool ema, dynamic;
    long long* extended;
};

TorchTensor experts_impl(const TorchTensor& x, const TorchTensor& logits,
                            const TorchTensor& cpu13, const TorchTensor& s13,
                            const TorchTensor& cpu2, const TorchTensor& s2,
                            const TorchTensor& addresses, const TorchTensor& state,
                            const TorchTensor& arena, bool direct, const Split* split, const Observe* observer = nullptr) {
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
    if (split) split->validate(x);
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

    int *miss = nullptr, *counters = nullptr;
    float* active_heat = nullptr;
    int active_batch = 0;
    const bool decode = observer && m <= 32 && observer->starts.size(0) == m+1;
    if (observer) {
        const auto& o = *observer;
        int batch = o.starts.size(0)-1;
        STD_TORCH_CHECK(batch > 0 && batch <= 32 && o.layer >= 0 && o.layer < 48 &&
                        o.step >= 0 && o.step < o.miss.size(0), "invalid V3 indices");
        check(o.starts, x, ScalarType::Int, {batch+1});
        check(o.heat, x, ScalarType::Float, {48,batch,128});
        check(o.last, x, ScalarType::Int, {48,128});
        check(o.miss, x, ScalarType::Int, {o.miss.size(0),48});
        STD_TORCH_CHECK(o.counters.numel()==6 || o.counters.numel()==9 || o.counters.numel()==13,"Counters shape");
        check(o.counters, x, ScalarType::Int, {o.counters.numel()});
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
    const bool dma = observer && observer->dma && !direct;
    auto transfer = dma ? &ready::resources(x.get_device_index(),stream) : nullptr;
    ready::Ticket ticket{transfer,state.mutable_data_ptr<int>(),slots};
    ready::Route route{dma ? transfer->device : nullptr,addresses.const_data_ptr<int>()};
    Scores policy{active_heat, observer?observer->live:nullptr, observer?observer->index:nullptr,
                  observer && observer->index ? observer->rows:active_batch,active_batch,
                  observer && observer->counters.numel()>=9?counters+6:nullptr,dma && observer->ema};
    if (decode) {
        auto compact = split ? compact_decode<true> : compact_decode<false>;
        compact<<<1, experts, 0, stream>>>(ids.const_data_ptr<int>(),m,slots,pitch,
            state.mutable_data_ptr<int>(),active_heat,
            observer->last.mutable_data_ptr<int>()+observer->layer*experts,
            observer->step,miss,counters,split?split->allow.const_data_ptr<int>():nullptr,
            split?split->limit:0,list,split?cpu->device:nullptr,rows,owners,plan,route,policy,
            observer->dynamic, observer->counters.numel()==13 ? counters+9 : nullptr, observer->extended!=nullptr,
            static_cast<const int4*>(x.const_data_ptr()),static_cast<int4*>(gate_up.mutable_data_ptr()));
        cuda_check(cudaGetLastError());
        if(split) {
            if(!observer->dynamic) {
                gather_inputs<<<split->limit,256,0,stream>>>(static_cast<const int4*>(x.const_data_ptr()),
                    list,cpu->device,static_cast<int4*>(gate_up.mutable_data_ptr()));
                cuda_check(cudaGetLastError());
            }
            cuda_check(cudaEventRecord(cpu->ready,stream));
        }
    } else if (split) split->submit(x, ids.mutable_data_ptr<int>(), state.const_data_ptr<int>(), slots, list,
                             static_cast<int4*>(gate_up.mutable_data_ptr()), miss, counters, active_heat, active_batch);
    const int smem = block_size * 16 + marlin_smem(block_size);
    auto bank = static_cast<int4*>(arena.mutable_data_ptr());
    const int num_units = arena.size(0), limit = std::min(experts, n);
    auto gemm = [&](const TorchTensor& a, const TorchTensor& s, TorchTensor& y,
                    int width, int k, const int4* host, bool down) {
        // W2 is one unit. Only untouched W13 banks guarantee adjacent units.
        const bool flat = direct || down;
        const bool hot = !dma && slots == experts;
        auto kernel = block_size == 48 ? expert_kernel<3>(flat,hot)
                    : block_size == 32 ? expert_kernel<2>(flat,hot) : expert_kernel<1>(flat,hot);
        if (observer && observer->trace)
            kernel = block_size == 48 ? expert_kernel<3,true>(flat,hot)
                   : block_size == 32 ? expert_kernel<2,true>(flat,hot) : expert_kernel<1,true>(flat,hot);
        // Each slot contains two W13 unit IDs followed by one W2 unit ID.
        auto units = addresses.const_data_ptr<int>() + (down ? 2 : 0);
        auto trace = observer && observer->trace ? observer->trace + (down ? 144*4 : 0) : nullptr;
        for (int first = 0; first < (dma ? 1 : limit); first += slots) {
            // With <=16 input rows a missing expert fits one M tile. Partial
            // banks fuse that write (or bypass it); no explicit transfer remains.
            if (!dma && !direct && (slots == experts || m > 16)) {
                dim3 grid(32, std::min(8, slots));
                fill_slots<<<grid, 256, 0, stream>>>(host, bank, plan, first, first + slots,
                                                    width * k / 32, units, num_units);
                cuda_check(cudaGetLastError());
            }
            kernel<<<144, 128, smem, stream>>>(
                static_cast<const int4*>(a.const_data_ptr()), bank, units, num_units, host,
                dma ? transfer->flags+(down?128:0) : nullptr,dma ? transfer->epoch : 0u,trace,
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
                          reinterpret_cast<int*>(plan + 1), slots, state.mutable_data_ptr<int>(), pitch, direct, block_size, miss, split != nullptr, counters,route,policy));
    cudaEvent_t desc_ready=nullptr;
    if (dma) {
        if (split && decode) desc_ready=cpu->ready;
        else {
            desc_ready=transfer->planned;
            cuda_check(cudaEventRecord(desc_ready,stream));
        }
    }
    gemm(x, s13, gate_up, 1536, 2048, host13, false);
    using Half = c10::Half;
    using Pair = vllm::PackedTypeConverter<Half>::Type;
    vllm::act_and_mul_kernel<Half, Pair, vllm::silu_kernel<Half>, vllm::packed_silu_kernel<Pair>,
                             true, true, false><<<n, 768 / 8, 0, stream>>>(
        static_cast<Half*>(act.mutable_data_ptr()), static_cast<const Half*>(gate_up.const_data_ptr()),
        768, 0.f, 1.f, 0.f);
    cuda_check(cudaGetLastError());
    gemm(act, s2, routed, 2048, 768, host2, true);
    if (dma) ticket.submit(cpu13.const_data_ptr(),cpu2.const_data_ptr(),bank,num_units,desc_ready,observer->host_trace);
    if (split) split->finish(weights.const_data_ptr<float>(), list, dma, observer->extended, decode && observer->dynamic);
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
    return experts_impl(x, logits, cpu13, s13, cpu2, s2, addresses, state, arena, direct, nullptr);
}

TorchTensor hybrid_forward(const TorchTensor& x, const TorchTensor& logits,
                            const TorchTensor& cpu13, const TorchTensor& s13,
                            const TorchTensor& cpu2, const TorchTensor& s2,
                            const TorchTensor& addresses, const TorchTensor& state,
                            const TorchTensor& arena, bool direct,
                            const TorchTensor& packed, const TorchTensor& allow, int64_t limit,
                            const TorchTensor& entries, const TorchTensor& stats, bool profile) {
    Split split{packed, allow, entries, stats, limit, profile};
    return experts_impl(x, logits, cpu13, s13, cpu2, s2, addresses, state, arena, direct, &split);
}

TorchTensor offline_forward(const TorchTensor& x, const TorchTensor& logits,
                            const TorchTensor& cpu13, const TorchTensor& s13,
                            const TorchTensor& cpu2, const TorchTensor& s2,
                            const TorchTensor& addresses, const TorchTensor& state,
                            const TorchTensor& arena, bool direct, const TorchTensor& starts,
                            const TorchTensor& heat, const TorchTensor& last, const TorchTensor& miss,
                            int64_t step, int64_t layer, const TorchTensor& packed, const TorchTensor& allow,
                            const TorchTensor& stats, const TorchTensor& counters,
                            int64_t policy, const std::optional<TorchTensor>& trace,
                            const std::optional<TorchTensor>& host_trace, bool gpu_probe,
                            const std::optional<TorchTensor>& live, const std::optional<TorchTensor>& index) {
    STD_TORCH_CHECK(policy>=0 && policy<=3,"Unknown DMA policy");
    if (trace) check(*trace,x,ScalarType::Long,{2,144,4});
    if (host_trace) {
        STD_TORCH_CHECK(host_trace->device().is_cpu(),"CPU profile buffer required");
        STD_TORCH_CHECK(host_trace->numel()==8 || host_trace->numel()==16, "Invalid CPU profile length");
        check(*host_trace,*host_trace,ScalarType::Long,{host_trace->numel()});
    }
    STD_TORCH_CHECK(live.has_value()==index.has_value() && layer>=0 && layer<48,"Invalid live rows");
    int rows=live?live->size(1):0;
    if(live) {
        STD_TORCH_CHECK(rows>=heat.size(1) && rows<=32,"Invalid live count");
        check(*live,x,ScalarType::Float,{48,rows,128});
        check(*index,x,ScalarType::Int,{rows});
    }
    Observe obs{starts, heat, last, miss, counters, step, layer, bool(policy),
                trace ? static_cast<long long*>(trace->mutable_data_ptr()) : nullptr,
                host_trace ? static_cast<long long*>(host_trace->mutable_data_ptr()) : nullptr,
                live?live->const_data_ptr<float>()+layer*rows*128:nullptr,
                index?index->const_data_ptr<int>():nullptr,rows,policy==1 || policy==3,policy==1,
                host_trace && host_trace->numel()==16 ? static_cast<long long*>(host_trace->mutable_data_ptr())+8:nullptr};
    bool dyn=policy==1 && starts.size(0)==x.size(0)+1;
    if (gpu_probe || addresses.size(0)==experts || x.size(0)>32 || (!dyn && x.size(0)<16))
        return experts_impl(x, logits, cpu13, s13, cpu2, s2, addresses, state, arena, direct, nullptr, &obs);
    auto entries=torch::stable::empty({x.size(0)*8, 2048}, ScalarType::Half, std::nullopt, x.device());
    Split split{packed, allow, entries, stats, dyn ? splitcost::cap : 12, false};
    return experts_impl(x, logits, cpu13, s13, cpu2, s2, addresses, state, arena, direct, &split, &obs);
}

STABLE_TORCH_LIBRARY_FRAGMENT(vmini, m) {
    m.def("moe_offline(Tensor x, Tensor logits, Tensor cpu13, Tensor s13, Tensor cpu2, Tensor s2, "
          "Tensor addresses, Tensor(a!) state, Tensor(b!) arena, bool direct, Tensor starts, "
          "Tensor(c!) heat, Tensor(d!) last, Tensor(e!) miss, int step, int layer, Tensor packed, "
          "Tensor allow, Tensor(f!) stats, Tensor(g!) counters, int dma=1, "
          "Tensor(h!)? trace=None, Tensor(i!)? host_trace=None, bool gpu_probe=False, Tensor? live=None, Tensor? index=None) -> Tensor");
    m.def("cpu_open(Tensor anchor, int first, int sibling) -> ()");
    m.def("cpu_close(Tensor anchor) -> ()");
    m.def("moe_cpu(Tensor x, Tensor logits, Tensor cpu13, Tensor s13, Tensor cpu2, Tensor s2, "
          "Tensor addresses, Tensor(a!) state, Tensor(b!) arena, bool direct, Tensor packed, "
          "Tensor allow, int limit, Tensor(c!) entries, Tensor(d!) stats, bool profile) -> Tensor");
    m.def("moe(Tensor x, Tensor logits, Tensor cpu13, Tensor s13, Tensor cpu2, Tensor s2, "
          "Tensor addresses, Tensor(a!) state, Tensor(b!) arena, bool direct=False) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(vmini, CUDA, m) {
    m.impl("cpu_open", TORCH_BOX(&cpu_open));
    m.impl("cpu_close", TORCH_BOX(&cpu_close));
    m.impl("moe_offline", TORCH_BOX(&offline_forward));
    m.impl("moe_cpu", TORCH_BOX(&hybrid_forward));
    m.impl("moe", TORCH_BOX(&experts_forward));
}
