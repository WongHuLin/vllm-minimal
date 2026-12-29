# SPDX-License-Identifier: Apache-2.0
# Qwen3 MoE computations adapted from vLLM and MoE Infer, see NOTICE.
"""Single-GPU greedy inference. The caller supplies token IDs."""
import json
from contextlib import closing, nullcontext
from itertools import accumulate, chain
from pathlib import Path

import torch
import triton
import triton.language as tl

from .cpu_experts import cpu_team, new_counters, read_counters, refill_scope, workers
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
    def __init__(self, path, gpu_expert_slots=128, *, kv_base_pages=0, min_avg_slots=None, cpu_first="auto",
                 eagle3=None):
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
        self._counts = new_counters(self.embedding.device)
        self.device = self.embedding.device
        self.online_stats = {}
        self.eps = cfg["rms_norm_eps"]
        self.context = cfg["max_position_embeddings"]
        generation = path / "generation_config.json"
        eos = json.loads(generation.read_text())["eos_token_id"] if generation.exists() else cfg["eos_token_id"]
        self.stop = {eos} if isinstance(eos, int) else set(eos)
        inv = 1.0 / cfg["rope_theta"] ** (torch.arange(0, 128, 2, device=self.device, dtype=torch.float32) / 128)
        phase = torch.outer(torch.arange(self.context, device=self.device, dtype=torch.float32), inv)
        self.rope = torch.cat((phase.cos(), phase.sin()), dim=-1).half()

        self.eagle3 = None
        if eagle3 is not None:
            from .eagle import Eagle3
            self.eagle3 = Eagle3(eagle3, self.embedding, self.context)

    @property
    def moe_stats(self):
        """Read the last generation's counters. No host readback during decoding."""
        return read_counters(self._counts)

    def _step(self, chunks, offsets, lengths, use_cpu=False, order=None, *, wide=False, features=None):
        selection = self.pool.selection
        if order is None:
            pages, heat = self.pool.reserve(lengths), selection.heat
        else:
            # Mixed prefill may skip blocked decodes. Reserve for the entire
            # pool, but gather page tables and heat only for forwarded rows.
            counts = [len(row) * 16 for row in self.pool.rows]
            for j, n in zip(order, lengths, strict=True):
                counts[j] = n
            index = torch.tensor(order, dtype=torch.long, device=self.device)
            pages = self.pool.reserve(counts).index_select(1, index)
            if pages.stride(0) % 4:
                size = pages.size(1) * pages.size(2)
                pages = torch.nn.functional.pad(pages.flatten(1), (0, -size % 4))[:, :size].view_as(pages)
            heat = selection.heat.index_select(1, index)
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
        refill = use_cpu and (max_q == 1 or wide) and len(sizes) <= 32
        with refill_scope(self.pool.state) if refill else nullcontext():
            for i, layer in enumerate(self.layers):
                if features is not None and i in (2, 24, 45):
                    # Preserve the residual sum before the in-place input norm.
                    features.append(x + residual)
                if i:
                    ops.fused_add_rms_norm(x, residual, layer.input_norm, self.eps)
                q, k, v = ops.linear(x, *layer.qkv).split((4096, 512, 512), dim=-1)
                q = ops.rms_norm(q.view(-1, 32, 128), layer.q_norm, self.eps)
                k = ops.rms_norm(k.view(-1, 4, 128), layer.k_norm, self.eps)
                ops.rotary_embedding(pos, q, k, self.rope)
                attn = ops.attention(q, k, v.view(-1, 4, 128), self.pool.storage, slots[i], starts, lengths, pages[i], max_q, wide)
                x = ops.linear(attn.flatten(1), *layer.out)
                ops.fused_add_rms_norm(x, residual, layer.post_norm, self.eps)
                x = ops.hybrid_moe(x, project(x, layer.gate), *layer.w13, *layer.w2,
                                   *self.pool.layer(i), starts, heat, selection.last,
                                   selection.step, i, layer.packed if use_cpu else None, self._counts, wide)
        if order is not None:
            selection.heat.index_copy_(1, index, heat)
        selection.step += 1
        ops.fused_add_rms_norm(x, residual, self.norm, self.eps)
        # A multi-row decode needs a prediction at every input position.
        return project(x if wide else x.index_select(0, starts[1:] - 1), self.head)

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

    def _feedback(self):
        torch.ops.vmini.split_feedback(self._counts, self._split_stats)
        return self._split_stats.tolist()

    @torch.inference_mode()
    def generate_online(self, prompts, arrivals=None, *, max_tokens=32, max_length=None, policy="physical"):
        """Use the FIFO. Arrivals are offsets in seconds. Only this path uses EAGLE-3."""
        from .online import run
        if policy not in ("physical", "compute"):
            raise ValueError("policy must be 'physical' or 'compute'")
        if policy == "compute" and self.cpu_team is None:
            raise ValueError("The compute policy requires CPU experts")
        limit = self.context if max_length is None else max_length
        with torch.cuda.device(self.device), workers(self.device, self.cpu_team):
            controller = nullcontext()
            if policy == "compute":
                from .policy import ComputePolicy
                self._split_stats = torch.empty(3, dtype=torch.float32, device="cpu")
                controller = closing(ComputePolicy(self.pool, self.cpu_team))
            with controller as active:
                draft = None
                if self.eagle3 is not None:
                    from .eagle import Session
                    draft = Session(self.eagle3)
                return run(self, prompts, arrivals, max_tokens, limit, active, draft)
