# SPDX-License-Identifier: Apache-2.0
"""FP16 EAGLE-3 single chain for Qwen3-30B-A3B, using the existing paged FA2."""
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .pool import HALF
from .scheduler import BATCH, PAGE

ops = torch.ops.vmini
WINDOW = 512
PAGES = WINDOW // PAGE
# RedHatAI/Qwen3-30B-A3B-speculator.eagle3, original or without the tied embedding.
CHECKPOINTS = {
    "d2d6e2e63e09dc755053ae5c98cdececae3611ae5e202d4fa5411126dd3b1dfa",
    "d47a61334e0116670293ef6970e703932b2589ed61c63a2233ed99d9839c659d",
}
EMBEDDING = "afe01077509c529dab2aab5284008d584ba9e9213b9ae4c6531b3f147fb0c8d1"


def window_start(end):
    return max(0, (end - WINDOW + PAGE - 1) // PAGE * PAGE)


class Eagle3:
    """Share the target embedding. No draft allocations come from the target pool."""

    def __init__(self, path, embedding, context):
        path = Path(path)
        if path.is_dir():
            path /= "shared.safetensors" if (path / "shared.safetensors").exists() else "model.safetensors"
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() not in CHECKPOINTS:
                raise ValueError("Unsupported EAGLE-3 checkpoint")
        if hashlib.sha256(embedding.cpu().numpy()).hexdigest() != EMBEDDING:
            raise ValueError("EAGLE-3 and target embeddings do not match")
        self.embedding = embedding
        device = embedding.device
        with safe_open(path, framework="pt", device="cpu") as f:
            def load(*names):
                w = [f.get_tensor(k + ".weight") for k in names]
                return (w[0] if len(w) == 1 else torch.cat(w)).half().to(device)

            self.fc = load("fc")
            self.qkv = load(*(f"layers.0.self_attn.{c}_proj" for c in "qkv"))
            self.out = load("layers.0.self_attn.o_proj")
            self.up = load("layers.0.mlp.gate_proj", "layers.0.mlp.up_proj")
            self.down = load("layers.0.mlp.down_proj")
            self.input_norm = load("layers.0.input_layernorm")
            self.hidden_norm = load("layers.0.hidden_norm")
            self.post = load("layers.0.post_attention_layernorm")
            self.norm = load("norm")
            self.head = load("lm_head")
            mapping = f.get_tensor("d2t") + torch.arange(64000)
            if not torch.equal(mapping, torch.where(f.get_tensor("t2d"))[0]):
                raise ValueError("Invalid draft vocabulary")
            self.mapping = mapping.to(device)

        inv = 1.0 / (10000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
        phase = torch.outer(torch.arange(context, dtype=torch.float32), inv)
        self.rope = torch.cat((phase.cos(), phase.sin()), 1).half().to(device)
        # Each native unit has 24 K pages followed by 24 V pages.
        units = (BATCH * PAGES + HALF - 1) // HALF
        self.kv = embedding.new_empty((units, 2, HALF, PAGE, 4, 128))

    def predict(self, ids, hidden, positions, slots, starts, lengths, pages, max_q):
        x = ops.rms_norm(self.embedding.index_select(0, ids), self.input_norm, 1e-6)
        residual = ops.rms_norm(hidden, self.hidden_norm, 1e-6)
        q, k, v = F.linear(torch.cat((x, residual), 1), self.qkv).split((4096, 512, 512), -1)
        q, k = q.contiguous().view(-1, 32, 128), k.contiguous().view(-1, 4, 128)
        ops.rotary_embedding(positions, q, k, self.rope)
        attn = ops.attention(q, k, v.view(-1, 4, 128),
                             self.kv, slots, starts, lengths, pages, max_q)
        if max_q > 1:
            last = starts[1:] - 1
            attn = attn.index_select(0, last)
            residual = residual.index_select(0, last)
        x = F.linear(attn.flatten(1), self.out)
        ops.fused_add_rms_norm(x, residual, self.post, 1e-6)
        gate, up = F.linear(x, self.up).chunk(2, dim=1)
        x = F.linear(F.silu(gate) * up, self.down)
        ops.fused_add_rms_norm(x, residual, self.norm, 1e-6)
        top = F.linear(x, self.head).argmax(-1)
        return self.mapping.index_select(0, top), residual


class Session:
    """A lane is owned by one live request and is invalidated on preemption."""

    def __init__(self, model):
        self.model = model
        self.lanes = {}
        self.free = list(reversed(range(BATCH)))
        self.known = {}
        self.base = {}
        self.pending = {}

    def discard(self, dead):
        for rid in dead:
            self.pending.pop(rid, None)
            if rid in self.lanes:
                self.free.append(self.lanes.pop(rid))
                del self.known[rid], self.base[rid]

    def record(self, step, offsets, chunks, features, emitted, ended):
        # Prefill and replay commit the entire input. Verification commits
        # the real input plus accepted children, excluding the pending token.
        self.discard(ended)
        h = torch.cat(features, dim=1)
        cursor = 0
        for rid, start, chunk, n in zip(step.ids, offsets, chunks, emitted, strict=True):
            width = n if step.decode else len(chunk)
            if rid not in ended:
                base = window_start(start + width)
                first = max(start, base)
                pieces = self.pending.setdefault(rid, [])
                while pieces and pieces[0][0] + len(pieces[0][1]) <= base:
                    pieces.pop(0)
                pieces.append((first, h[cursor + first - start:cursor + width]))
            cursor += len(chunk)

    def _layout(self, keys, starts, ends):
        pos, slots, cu, lens, table = [], [], [0], [], []
        for rid, first, end in zip(keys, starts, ends, strict=True):
            lane = self.lanes[rid]
            # Even a rejected child may have overwritten the oldest page.
            base = self.base[rid] = max(self.base[rid], window_start(end))
            if not 0 <= base <= first < end:
                raise RuntimeError("Invalid draft window")
            pages = [lane * PAGES + (base // PAGE + i) % PAGES for i in range(PAGES)]
            pages = [2 * HALF * (p // HALF) + p % HALF for p in pages]
            pos.extend(range(first, end))
            slots.extend(pages[(t - base) // PAGE] * PAGE + t % PAGE for t in range(first, end))
            cu.append(len(pos))
            lens.append(end - base)
            table.extend(pages)
        data = torch.tensor(pos + slots + cu + lens + table, device=self.model.kv.device)
        p, a, c, lengths, t = data.split([len(z) for z in (pos, slots, cu, lens, table)])
        max_q = max(b - a for a, b in zip(starts, ends))
        return p, a, c.int(), lengths.int(), t.int().view(len(keys), PAGES), max_q

    def propose(self, step, tokens, caps):
        drafts = [[] for _ in step.ids]
        active = [j for j, k in enumerate(caps) if k]
        if not active:
            return drafts
        starts, words, parts = [], [], []
        for j in active:
            rid = step.ids[j]
            if rid not in self.lanes:
                self.lanes[rid] = self.free.pop()
                self.known[rid] = self.base[rid] = 0
            end = step.contexts[j] - 1
            first = max(self.known[rid], self.base[rid], window_start(end))
            starts.append(first)
            # Target features at t are paired with the committed ID at t+1.
            words.extend(tokens[rid][first + 1:end + 1])
            cursor = first
            for p, part in self.pending.pop(rid, ()):
                if p + len(part) <= cursor:
                    continue
                if p > cursor:
                    raise RuntimeError("Missing committed draft history")
                parts.append(part[cursor - p:])
                cursor = p + len(part)
            if cursor != end or first >= end:
                raise RuntimeError("Misaligned draft features")
            self.known[rid] = end

        ids = torch.tensor(words, device=self.model.kv.device)
        h = F.linear(torch.cat(parts), self.model.fc)
        proposals, order = [], []
        for depth in range(max(caps)):
            if depth:
                keep = [i for i, j in enumerate(active) if caps[j] > depth]
                if len(keep) < len(active):
                    index = torch.tensor(keep, device=ids.device)
                    ids, h = ids.index_select(0, index), h.index_select(0, index)
                    active = [active[i] for i in keep]
                starts = [step.contexts[j] + depth - 2 for j in active]
            keys = [step.ids[j] for j in active]
            ends = [step.contexts[j] + depth - 1 for j in active]
            ids, h = self.model.predict(ids, h, *self._layout(keys, starts, ends))
            proposals.append(ids)
            order.extend(active)
        for j, token in zip(order, torch.cat(proposals).tolist(), strict=True):
            drafts[j].append(token)
        return drafts
