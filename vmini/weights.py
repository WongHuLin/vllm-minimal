# SPDX-License-Identifier: Apache-2.0
"""One checkpoint layout: Qwen3-30B-A3B symmetric GPTQ v1, FP16, group 128."""
from dataclasses import dataclass

import torch
from safetensors import safe_open


def check_config(cfg):
    model = dict(model_type="qwen3_moe", hidden_size=2048, num_hidden_layers=48,
                 num_attention_heads=32, num_key_value_heads=4, head_dim=128,
                 num_experts=128, num_experts_per_tok=8, moe_intermediate_size=768,
                 vocab_size=151936, norm_topk_prob=True, hidden_act="silu",
                 attention_bias=False, decoder_sparse_step=1)
    quant = dict(quant_method="gptq", bits=4, group_size=128, sym=True, desc_act=False)
    q = cfg.get("quantization_config") or {}
    for expected, actual in [(model, cfg), (quant, q)]:
        for key, value in expected.items():
            if actual.get(key) != value:
                raise ValueError(f"Expected {key}={value}, got {actual.get(key)}")
    if (q.get("checkpoint_format", "gptq") != "gptq" or cfg.get("rope_scaling")
            or cfg.get("use_sliding_window") or cfg.get("mlp_only_layers")):
        raise ValueError("Unsupported GPTQ, RoPE or layer layout")


@dataclass
class Layer:
    input_norm: torch.Tensor
    qkv: tuple
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    out: tuple
    post_norm: torch.Tensor
    gate: torch.Tensor
    w13: tuple
    w2: tuple
    cache: tuple


def pack(get, *names):
    weights, scales = [], []
    for name in names:
        w, s = get(name + ".qweight"), get(name + ".scales")
        z, g = get(name + ".qzeros"), get(name + ".g_idx")
        k, n = w.shape[0] * 8, w.shape[1]
        if (w.dtype != torch.int32 or s.dtype != torch.float16 or s.shape != (k // 128, n)
                or z.dtype != torch.int32 or z.shape != (k // 128, n // 8)
                or not torch.all(z == 0x77777777) or g.dtype != torch.int32
                or not torch.equal(g, torch.arange(k, dtype=torch.int32) // 128)):
            raise ValueError(f"Invalid GPTQ layout for {name}")
        weights.append(w)
        scales.append(s)
    w = torch.cat(weights, dim=1).cuda()
    s = torch.cat(scales, dim=1).cuda()
    # vLLM Marlin scale permutation transposes each contiguous 8x8 group.
    s = s.view(-1, 8, 8).transpose(1, 2).reshape_as(s)
    return torch.ops.vmini.gptq_marlin_repack(w, w.size(0) * 8, w.size(1), 4, False), s


def load(path, slots, pool=None):
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as f:
        def fp16(key, *shape):
            t = f.get_tensor(key + ".weight")
            if t.dtype != torch.float16 or t.shape != shape:
                raise ValueError(f"Invalid FP16 tensor for {key}")
            return t.cuda()

        def layer(i):
            prefix = f"model.layers.{i}."
            attn = prefix + "self_attn."
            mlp = prefix + "mlp."

            cache = []
            banks = pool.weights(i) if pool else None

            def bank(*parts):
                rows = [pack(f.get_tensor, *(f"{mlp}experts.{e}.{p}_proj" for p in parts))
                        for e in range(128)]
                w, scales = (torch.stack(column) for column in zip(*rows))
                if pool or slots < 128:
                    # All experts may be evicted. Keep immutable packed weights
                    # in host memory, and keep all scales in expert ID order.
                    cache.append(torch.empty_like(w, device="cpu", pin_memory=True).copy_(w))
                    if pool:
                        w = banks[len(cache) - 1].copy_(w[:slots])
                    else:
                        w = w[:slots].clone()
                return w, scales

            w13, w2 = bank("gate", "up"), bank("down")
            if pool:
                cache.extend((pool.state[i], pool.physical[i]))
            elif cache:
                state = torch.zeros((2, slots), dtype=torch.int32, device="cuda")
                state[0] = torch.arange(slots, device="cuda")  # owners, then idle steps
                cache.append(state)

            return Layer(
                fp16(prefix + "input_layernorm", 2048),
                pack(f.get_tensor, *(attn + p + "_proj" for p in "qkv")),
                fp16(attn + "q_norm", 128), fp16(attn + "k_norm", 128),
                pack(f.get_tensor, attn + "o_proj"),
                fp16(prefix + "post_attention_layernorm", 2048),
                fp16(mlp + "gate", 128, 2048), w13, w2, tuple(cache),
            )

        return (fp16("model.embed_tokens", 151936, 2048), [layer(i) for i in range(48)],
                fp16("model.norm", 2048), fp16("lm_head", 151936, 2048))
