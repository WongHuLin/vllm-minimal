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

    def forward(self, x, logits, layer, bank, packed, allow, limit, *, profile=False):
        """Return output, weighted routes and [jobs, CPU us, select+gather us, return+scatter us].

        Limit counts expanded routes. Each eligible missing expert fits as a whole or
        remains on the original GPU path. Unprofiled calls do not wait for GPU output.
        """
        entries = x.new_empty((len(x)*8, 2048))
        stats = torch.empty(4, dtype=torch.float32, device='cpu')
        y = torch.ops.vmini.moe_cpu(x, logits, *layer.w13, *layer.w2, *bank,
                                    packed, allow, limit, entries, stats, profile)
        return y, entries, stats
