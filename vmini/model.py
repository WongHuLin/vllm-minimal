# SPDX-License-Identifier: Apache-2.0
# Qwen3 MoE computations adapted from vLLM and MoE Infer, see NOTICE.
"""Single-GPU greedy inference. The caller supplies token IDs."""
import json
from itertools import accumulate, chain
from pathlib import Path

import torch
import triton
import triton.language as tl

from .cpu_experts import cpu_team, workers
from .pool import Pool
from .weights import check_config, load

ops = torch.ops.vmini


@triton.jit
def _project(X, W, Y, M, N: tl.constexpr, K: tl.constexpr):
    # Keep the same reduction tree across batch sizes.
    m = tl.program_id(0) * 16 + tl.arange(0, 16)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 64)
    acc = tl.full((16, 64), 0, tl.float32)
    for j in range(K // 64):
        x = tl.load(X + m[:, None] * K + j * 64 + k[None, :], m[:, None] < M, 0)
        w = tl.load(W + n[None, :] * K + j * 64 + k[:, None], n[None, :] < N, 0)
        acc = tl.dot(x, w, acc)
    tl.store(Y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


def project(x, weight):
    m, k = x.shape
    n = weight.size(0)
    y = x.new_empty((m, n))
    _project[(triton.cdiv(m, 16), triton.cdiv(n, 64))](x, weight, y, m, n, k, num_warps=4)
    return y


class LLM:
    @torch.inference_mode()
    def __init__(self, path, gpu_expert_slots=128, *, kv_base_pages=0, min_avg_slots=None, cpu_first="auto"):
        if type(gpu_expert_slots) is not int or not 1 <= gpu_expert_slots <= 128:
            raise ValueError("gpu_expert_slots must be an integer in [1, 128]")
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        check_config(cfg)
        if torch.cuda.get_device_capability() != (8, 6):
            raise ValueError("This build requires SM86")
        torch.ops.load_library(str(Path(__file__).with_name("ops.so")))
        self.cpu_team = cpu_team(torch.cuda.current_device(), cpu_first)
        self.pool = Pool(gpu_expert_slots, kv_base_pages, min_avg_slots)
        self.embedding, self.layers, self.norm, self.head = load(path, self.pool, self.cpu_team is not None)
        self._counts = torch.zeros(13, device=self.embedding.device, dtype=torch.int32)
        self.device = self.embedding.device
        self.eps = cfg["rms_norm_eps"]
        self.context = cfg["max_position_embeddings"]
        generation = path / "generation_config.json"
        eos = json.loads(generation.read_text())["eos_token_id"] if generation.exists() else cfg["eos_token_id"]
        self.stop = {eos} if isinstance(eos, int) else set(eos)
        inv = 1.0 / cfg["rope_theta"] ** (torch.arange(0, 128, 2, device=self.device, dtype=torch.float32) / 128)
        phase = torch.outer(torch.arange(self.context, device=self.device, dtype=torch.float32), inv)
        self.rope = torch.cat((phase.cos(), phase.sin()), dim=-1).half()

    @property
    def moe_stats(self):
        """Read the last generation's counters. No host readback during decoding."""
        routes, experts, eligible, split, bypass, misses, active, single, multi, repeated, repeated_rows, peak, dynamic = self._counts.tolist()
        return dict(activations=active, misses=misses, hits=active-misses,
                    dma_refills=misses-experts-bypass, read_only=bypass,
                    read_only_single_tile=single, read_only_multi_tile=multi,
                    cpu_experts=experts, cpu_routes=routes, cpu_peak_routes=peak,
                    cpu_multi_experts=repeated, cpu_multi_routes=repeated_rows,
                    cpu_eligible_calls=eligible, cpu_split_calls=split, dynamic_calls=dynamic)

    def _step(self, chunks, offsets, lengths, use_cpu=False):
        pages = self.pool.reserve(lengths)
        sizes = list(map(len, chunks))
        starts = torch.tensor(list(accumulate(sizes, initial=0)), dtype=torch.int32, device=self.device)
        positions = list(map(range, offsets, lengths))
        lengths = torch.tensor(lengths, dtype=torch.int32, device=self.device)
        pos = torch.tensor(list(chain.from_iterable(positions)), device=self.device)
        stride = pages.size(-1) * 16
        slots = torch.tensor([i * stride + p for i, row in enumerate(positions) for p in row], device=self.device)
        # Resolve every layer's writes from the same table FA2 reads.
        slots = pages.flatten(1).index_select(1, slots // 16).long() * 16 + slots % 16
        max_q = max(sizes)
        ids = torch.tensor(list(chain.from_iterable(chunks)), device=self.device)
        residual = self.embedding[ids]
        x = ops.rms_norm(residual, self.layers[0].input_norm, self.eps)
        selection = self.pool.selection
        for i, layer in enumerate(self.layers):
            if i:
                ops.fused_add_rms_norm(x, residual, layer.input_norm, self.eps)
            q, k, v = ops.linear(x, *layer.qkv).split((4096, 512, 512), dim=-1)
            q = ops.rms_norm(q.view(-1, 32, 128), layer.q_norm, self.eps)
            k = ops.rms_norm(k.view(-1, 4, 128), layer.k_norm, self.eps)
            ops.rotary_embedding(pos, q, k, self.rope)
            attn = ops.attention(q, k, v.view(-1, 4, 128), self.pool.storage, slots[i], starts, lengths, pages[i], max_q)
            x = ops.linear(attn.flatten(1), *layer.out)
            ops.fused_add_rms_norm(x, residual, layer.post_norm, self.eps)
            x = ops.hybrid_moe(x, project(x, layer.gate), *layer.w13, *layer.w2,
                               *self.pool.layer(i), starts, selection.heat, selection.last,
                               selection.step, i, layer.packed if use_cpu else None, self._counts)
        selection.step += 1
        ops.fused_add_rms_norm(x, residual, self.norm, self.eps)
        return project(x.index_select(0, starts[1:] - 1), self.head)

    @torch.inference_mode()
    def generate(self, prompts: list[list[int]], max_tokens: int = 32) -> list[list[int]]:
        """Return generated token IDs per prompt, including a terminating EOS."""
        if not prompts or not all(prompts) or type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Expected nonempty prompts and a positive generation length")
        if any(type(t) is not int or not 0 <= t < 151936 for row in prompts for t in row):
            raise ValueError("Invalid token ID")
        capacity = max(map(len, prompts)) + max_tokens - 1
        if capacity > self.context or sum(map(len, prompts)) > 16384:
            raise ValueError("Context or prefill batch too long")
        with torch.cuda.device(self.device), workers(self.device, self.cpu_team):
            return self._generate(prompts, max_tokens)

    def _generate(self, prompts, max_tokens):
        self._counts.zero_()
        active = list(range(len(prompts)))
        result = [[] for _ in prompts]
        offsets = [0] * len(prompts)
        chunks = prompts
        self.pool.begin(len(prompts))
        try:
            for step in range(max_tokens):
                lengths = [off + len(row) for off, row in zip(offsets, chunks)]
                tokens = self._step(chunks, offsets, lengths, self.cpu_team is not None).argmax(-1).tolist()
                for i, token in zip(active, tokens):
                    result[i].append(token)
                if step + 1 == max_tokens:
                    break
                keep = [j for j, t in enumerate(tokens) if t not in self.stop]
                if not keep:
                    break
                if len(keep) != len(active):
                    self.pool.release(keep)
                    active = [active[j] for j in keep]
                offsets = [lengths[j] for j in keep]
                chunks = [[tokens[j]] for j in keep]
            return result
        finally:
            self.pool.release([])
