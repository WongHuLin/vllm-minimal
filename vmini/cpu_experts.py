# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM86/AVX-512 decode split. The caller supplies eligible expert IDs."""
import ctypes as C
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def pack_experts(get, layer):
    """CPU W4A16 layout for the same symmetric GPTQ group-128 rows as weights.pack."""
    lib = C.CDLL(str(ROOT / 'cpu.so'))
    lib.ht_bytes.restype = C.c_size_t
    lib.ht_pack.argtypes = [C.c_void_p] * 7
    result = torch.empty((128, lib.ht_bytes()), dtype=torch.uint8)
    for e, dest in enumerate(result):
        args = []
        for proj, k, n in [('gate', 2048, 768), ('up', 2048, 768), ('down', 768, 2048)]:
            name = f'model.layers.{layer}.mlp.experts.{e}.{proj}_proj.'
            q, s = get(name+'qweight'), get(name+'scales')
            if (q.shape != (k//8, n) or q.dtype != torch.int32 or s.shape != (k//128, n)
                    or s.dtype != torch.float16 or not (q.is_cpu and s.is_cpu)
                    or not (q.is_contiguous() and s.is_contiguous())):
                raise ValueError('Invalid CPU W4A16 operand')
            args.extend([q, s])
        if lib.ht_pack(dest.data_ptr(), *(a.data_ptr() for a in args)):
            raise RuntimeError('Failed to pack CPU weights')
    return result


class CPUExperts:
    """A caller-owned single-stream 32-core team, usable across multiple layers."""

    def __init__(self, first_cpu, sibling_offset=0):
        self.first_cpu = first_cpu
        self.sibling_offset = sibling_offset

    def __enter__(self):
        self.anchor = torch.empty(0, device='cuda')
        self.affinity = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, {self.first_cpu + 31})
            torch.ops.vmini.cpu_open(self.anchor, self.first_cpu, self.sibling_offset)
        except BaseException:
            os.sched_setaffinity(0, self.affinity)
            raise
        return self

    def __exit__(self, *args):
        try:
            torch.ops.vmini.cpu_close(self.anchor)
        finally:
            os.sched_setaffinity(0, self.affinity)

class MissPolicy:
    """Single-stream fixed-cache policy. Heat follows request IDs across batch changes."""

    def __init__(self, path, device):
        from safetensors import safe_open
        with safe_open(path / "model.safetensors", framework="pt", device="cpu") as weights:
            self.packed = [pack_experts(weights.get_tensor, i) for i in range(48)]
        self.allow = torch.ones(128, device=device, dtype=torch.int32)
        self.last = self.allow.new_empty(48, 128)
        self.counters = self.allow.new_empty(6)
        self.stats = torch.empty(4, dtype=torch.float32, device="cpu")

    def reset(self, misses=None):
        self.last.fill_(-1)
        self.counters.zero_()
        self.misses = self.allow.new_empty(1, 48) if misses is None else misses
        self.step = 0
        self.ids = []
        self.saved = {}
        self.heat = None

    def select(self, ids, offsets, running=()):
        """Restore heat for scheduled rows only. A new prompt starts with zero heat."""
        if ids == self.ids and all(offsets):
            return
        if self.ids:
            self.saved.update(zip(self.ids, self.heat.unbind(1)))
            keep = set(running).union(ids)
            self.saved = {k: v for k, v in self.saved.items() if k in keep}
        self.heat = torch.zeros((48, len(ids), 128), device=self.allow.device, dtype=torch.float32)
        for i, (rid, pos) in enumerate(zip(ids, offsets)):
            row = self.saved.pop(rid, None)
            if pos and row is not None:
                self.heat[:, i].copy_(row)
        self.ids = list(ids)

    def forward(self, x, logits, layer, starts, i):
        return torch.ops.vmini.moe_offline(
            x, logits, *layer.w13, *layer.w2, *layer.cache, starts, self.heat, self.last,
            self.misses, self.step, i, self.packed[i], self.allow, self.stats, self.counters)
