# SPDX-License-Identifier: Apache-2.0
# Qwen3 MoE computations adapted from vLLM and MoE Infer, see NOTICE.
"""Single-GPU greedy inference. The caller supplies token IDs."""
import json
from contextlib import contextmanager
from itertools import accumulate, chain
from pathlib import Path

import torch
import triton
import triton.language as tl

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
    def __init__(self, path, gpu_expert_slots=128):
        if type(gpu_expert_slots) is not int or not 1 <= gpu_expert_slots <= 128:
            raise ValueError("gpu_expert_slots must be an integer in [1, 128]")
        path = Path(path)
        self.path = path
        self.policy = None
        cfg = json.loads((path / "config.json").read_text())
        check_config(cfg)
        if torch.cuda.get_device_capability() != (8, 6):
            raise ValueError("This build requires SM86")
        torch.ops.load_library(str(Path(__file__).with_name("ops.so")))
        self.embedding, self.layers, self.norm, self.head = load(path, gpu_expert_slots)
        self.device = self.embedding.device
        self.eps = cfg["rms_norm_eps"]
        self.context = cfg["max_position_embeddings"]
        generation = path / "generation_config.json"
        eos = json.loads(generation.read_text())["eos_token_id"] if generation.exists() else cfg["eos_token_id"]
        self.stop = {eos} if isinstance(eos, int) else set(eos)
        inv = 1.0 / cfg["rope_theta"] ** (torch.arange(0, 128, 2, device=self.device, dtype=torch.float32) / 128)
        phase = torch.outer(torch.arange(self.context, device=self.device, dtype=torch.float32), inv)
        self.rope = torch.cat((phase.cos(), phase.sin()), dim=-1).half()

    @contextmanager
    def hybrid(self, first_cpu, sibling_offset=0):
        """Enable V4 miss handling on fixed slots for the lifetime of this context."""
        from .cpu_experts import CPUExperts, MissPolicy
        if not self.layers[0].cache or self.policy is not None:
            raise ValueError("Expected an offloaded model without an active policy")
        with torch.cuda.device(self.device):
            policy = MissPolicy(self.path, self.device)
            with CPUExperts(first_cpu, sibling_offset):
                try:
                    self.policy = policy
                    yield policy
                finally:
                    self.policy = None

    def _step(self, chunks, offsets, pages, cache):
        sizes = list(map(len, chunks))
        starts = torch.tensor(list(accumulate(sizes, initial=0)), dtype=torch.int32, device=self.device)
        positions = [range(off, off + n) for off, n in zip(offsets, sizes)]
        lengths = torch.tensor([row.stop for row in positions], dtype=torch.int32, device=self.device)
        pos = torch.tensor(list(chain.from_iterable(positions)), device=self.device)
        stride = pages.size(-1) * 16
        slots = torch.tensor([i * stride + p for i, row in enumerate(positions) for p in row], device=self.device)
        max_q = max(sizes)
        ids = torch.tensor(list(chain.from_iterable(chunks)), device=self.device)
        residual = self.embedding[ids]
        x = ops.rms_norm(residual, self.layers[0].input_norm, self.eps)
        for i, (layer, kv) in enumerate(zip(self.layers, cache)):
            if i:
                ops.fused_add_rms_norm(x, residual, layer.input_norm, self.eps)
            q, k, v = ops.linear(x, *layer.qkv).split((4096, 512, 512), dim=-1)
            q = ops.rms_norm(q.view(-1, 32, 128), layer.q_norm, self.eps)
            k = ops.rms_norm(k.view(-1, 4, 128), layer.k_norm, self.eps)
            ops.rotary_embedding(pos, q, k, self.rope)
            attn = ops.attention(q, k, v.view(-1, 4, 128), kv, slots, starts, lengths, pages, max_q)
            x = ops.linear(attn.flatten(1), *layer.out)
            ops.fused_add_rms_norm(x, residual, layer.post_norm, self.eps)
            logits = project(x, layer.gate)
            if self.policy is None:
                x = ops.moe(x, logits, *layer.w13, *layer.w2, *layer.cache)
            else:
                x = self.policy.forward(x, logits, layer, starts, i)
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
        if self.policy is not None:
            if batch > 32:
                raise ValueError("Hybrid dispatch supports up to 32 requests")
            self.policy.reset()
            self.policy.select(list(range(batch)), [0] * batch)
        blocks = batch * ((capacity + 15) // 16)
        pages = torch.arange(blocks, device=self.device, dtype=torch.int32).view(batch, -1)
        cache = self.embedding.new_empty((48, 2, blocks, 16, 4, 128))
        offsets = [0] * batch
        result = [[] for _ in prompts]
        chunks = prompts
        for _ in range(max_tokens):
            logits = self._step(chunks, offsets, pages, cache)
            tokens = logits.argmax(-1).tolist()
            for i, token in enumerate(tokens):
                offsets[i] += len(chunks[i])
                if not result[i] or result[i][-1] not in self.stop:
                    result[i].append(token)
            if all(row[-1] in self.stop for row in result):
                break
            chunks = [[t] for t in tokens]
        return result
