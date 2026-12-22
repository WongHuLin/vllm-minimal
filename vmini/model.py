# SPDX-License-Identifier: Apache-2.0
# Qwen3 MoE computations adapted from vLLM and MoE Infer, see NOTICE.
"""Single-GPU greedy inference. The caller supplies token IDs."""
import json
from itertools import accumulate, chain
from pathlib import Path

import torch
import triton
import triton.language as tl

from .pool import Pool
from .weights import check_config, load

ops = torch.ops.vmini


@triton.jit
def _project(X, W, Y, M, N: tl.constexpr, K: tl.constexpr):
    # Keep gate and vocabulary projections on the same reduction tree for all M.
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
    def __init__(self, path, gpu_expert_slots=128, *, kv_base_pages=None):
        if type(gpu_expert_slots) is not int or not 1 <= gpu_expert_slots <= 128:
            raise ValueError("gpu_expert_slots must be an integer in [1, 128]")
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        check_config(cfg)
        if torch.cuda.get_device_capability() != (8, 6):
            raise ValueError("This build requires SM86")
        torch.ops.load_library(str(Path(__file__).with_name("ops.so")))
        self.pool = None if kv_base_pages is None else Pool(gpu_expert_slots, kv_base_pages)
        self.embedding, self.layers, self.norm, self.head = load(path, gpu_expert_slots, self.pool)
        if self.pool:
            self.pool.layers = self.layers
        self.device = self.embedding.device
        self.eps = cfg["rms_norm_eps"]
        self.context = cfg["max_position_embeddings"]
        generation = path / "generation_config.json"
        eos = json.loads(generation.read_text())["eos_token_id"] if generation.exists() else cfg["eos_token_id"]
        self.stop = {eos} if isinstance(eos, int) else set(eos)
        inv = 1.0 / cfg["rope_theta"] ** (torch.arange(0, 128, 2, device=self.device).float() / 128)
        phase = torch.outer(torch.arange(self.context, device=self.device).float(), inv)
        self.rope = torch.cat((phase.cos(), phase.sin()), dim=-1).half()
        self.scale = torch.ones((), device=self.device, dtype=torch.float32)

    def _norm(self, x, weight):
        out = torch.empty_like(x)
        ops.rms_norm(out, x, weight, self.eps)
        return out

    def _step(self, chunks, offsets, pages, cache):
        sizes = list(map(len, chunks))
        starts = torch.tensor(list(accumulate(sizes, initial=0)), dtype=torch.int32, device=self.device)
        lengths = torch.tensor([i + n for i, n in zip(offsets, sizes)], dtype=torch.int32, device=self.device)
        pos = torch.tensor([p for i, n in zip(offsets, sizes) for p in range(i, i+n)], device=self.device)
        write = [i * pages.size(-1) * 16 + p for i, (off, n) in
                 enumerate(zip(offsets, sizes)) for p in range(off, off + n)]
        slots = torch.tensor(write, device=self.device)
        if pages.ndim == 3:
            # Resolve every layer's writes from the same table FA2 reads.
            slots = pages.flatten(1).index_select(1, slots // 16).long() * 16 + slots % 16
        ids = torch.tensor(list(chain.from_iterable(chunks)), device=self.device)
        residual = self.embedding[ids]
        x = self._norm(residual, self.layers[0].input_norm)
        for i, (layer, kv) in enumerate(zip(self.layers, cache)):
            if i:
                ops.fused_add_rms_norm(x, residual, layer.input_norm, self.eps)
            q, k, v = ops.linear(x, *layer.qkv).split((4096, 512, 512), dim=-1)
            q = self._norm(q.view(-1, 32, 128), layer.q_norm)
            k = self._norm(k.view(-1, 4, 128), layer.k_norm)
            ops.rotary_embedding(pos, q.flatten(1), k.flatten(1), 128, self.rope, True)
            ops.reshape_and_cache_flash(k, v.view(-1, 4, 128), kv[0], kv[1],
                                        slots[i] if slots.ndim == 2 else slots,
                                        "auto", self.scale, self.scale)
            attn = ops.attention(q, kv, starts, lengths, pages[i] if pages.ndim == 3 else pages, max(sizes))
            x = ops.linear(attn.flatten(1), *layer.out)
            ops.fused_add_rms_norm(x, residual, layer.post_norm, self.eps)
            x = ops.moe(x, project(x, layer.gate), *layer.w13, *layer.w2, *layer.cache)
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
        batch = len(prompts)
        pool = self.pool
        if pool:
            pool.begin(batch)
            cache = pool.cache
        else:
            blocks = batch * ((capacity + 15) // 16)
            pages = torch.arange(blocks, device=self.device, dtype=torch.int32).view(batch, -1)
            cache = self.embedding.new_empty((48, 2, blocks, 16, 4, 128))
        try:
            active = list(range(batch))
            offsets = [0] * batch
            result = [[] for _ in prompts]
            chunks = prompts
            for step in range(max_tokens):
                lengths = [off + len(row) for off, row in zip(offsets, chunks)]
                if pool:
                    pages = pool.reserve(lengths)
                logits = self._step(chunks, offsets, pages, cache)
                tokens = logits.argmax(-1).tolist()
                for i, token in zip(active, tokens):
                    if not result[i] or result[i][-1] not in self.stop:
                        result[i].append(token)
                if step + 1 == max_tokens or all(row[-1] in self.stop for row in result):
                    break
                if pool and any(t in self.stop for t in tokens):
                    keep = [j for j, t in enumerate(tokens) if t not in self.stop]
                    pool.release(keep)
                    active = [active[j] for j in keep]
                    lengths = [lengths[j] for j in keep]
                    tokens = [tokens[j] for j in keep]
                offsets = lengths
                chunks = [[t] for t in tokens]
            return result
        finally:
            if pool:
                pool.release([])
