// SPDX-License-Identifier: Apache-2.0
// Selected vLLM tensor schemas. Keep registration local to vmini.
#include "ops.h"
using torch::stable::Tensor;
Tensor attention(Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, int64_t);
Tensor linear(const Tensor&, const Tensor&, const Tensor&);
Tensor experts_forward(const Tensor&, Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                       const std::optional<Tensor>&, const std::optional<Tensor>&, const std::optional<Tensor>&,
                       const std::optional<Tensor>&);

STABLE_TORCH_LIBRARY_FRAGMENT(vmini, m) {
    m.def("gptq_marlin_repack(Tensor w, SymInt k, SymInt n, int bits, bool a8) -> Tensor");
    m.def("attention(Tensor q, Tensor kv, Tensor starts, Tensor lengths, Tensor pages, int max_q) -> Tensor");
    m.def("linear(Tensor x, Tensor w, Tensor scales) -> Tensor");
    m.def("moe(Tensor x, Tensor logits, Tensor(a!) w13, Tensor s13, Tensor(b!) w2, Tensor s2, Tensor? cpu13=None, Tensor? cpu2=None, Tensor(c!)? state=None, Tensor(d!)? arena=None) -> Tensor");
    m.def("rms_norm(Tensor! out, Tensor x, Tensor? weight, float eps) -> ()");
    m.def("fused_add_rms_norm(Tensor! x, Tensor! residual, Tensor? weight, float eps) -> ()");
    m.def("rotary_embedding(Tensor pos, Tensor! q, Tensor!? k, int dim, Tensor cache, bool neox, int offset=0, bool inverse=False) -> ()");
    m.def("reshape_and_cache_flash(Tensor k, Tensor v, Tensor! keys, Tensor! values, Tensor slots, str dtype, Tensor ks, Tensor vs) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(vmini, CUDA, m) {
    m.impl("attention", TORCH_BOX(&attention));
    m.impl("linear", TORCH_BOX(&linear));
    m.impl("moe", TORCH_BOX(&experts_forward));
    m.impl("rms_norm", TORCH_BOX(&rms_norm));
    m.impl("fused_add_rms_norm", TORCH_BOX(&fused_add_rms_norm));
    m.impl("rotary_embedding", TORCH_BOX(&rotary_embedding));
    m.impl("reshape_and_cache_flash", TORCH_BOX(&reshape_and_cache_flash));
}
