# SPDX-License-Identifier: Apache-2.0
"""One real A10 MoE layer and a guarded partial cache for operator tests."""
import os
from pathlib import Path

import torch
from safetensors import safe_open

from vmini import cpu_experts as cpu
from vmini import weights
from vmini.pool import UNIT_WORDS


class ExpertLayer:
    @torch.inference_mode()
    def __init__(self):
        self.gpu = torch.device("cuda", torch.cuda.current_device())
        self.team = cpu.cpu_team(self.gpu.index, "auto")
        if not self.team:
            raise RuntimeError("MoE tests require 32 physical cores with AVX-512 FP16")
        torch.ops.load_library(str(Path(weights.__file__).with_name("ops.so")))
        with safe_open(Path(os.environ["MODEL"]) / "model.safetensors", framework="pt", device="cpu") as f:
            w13, w2 = weights.expert_weights(f.get_tensor, 0)
            self.params = (*w13, *w2)
            self.packed = cpu.pack_experts(f.get_tensor, 0)
        units = torch.arange(384, dtype=torch.int32, device=self.gpu).view(128, 3)
        state = units.new_zeros((2, 128))
        state[0] = torch.arange(128, device=self.gpu)
        self.bank = torch.cat([w.cuda().view(128, -1, UNIT_WORDS) for w in (w13[0], w2[0])], 1)
        self.full = units, state, self.bank.flatten(0, 1), False

    def partial(self, owners, layers=1):
        # Separate both W13 halves and W2, with guard units at either end.
        slots = len(owners)
        pitch = (slots + 3) // 4 * 4
        state = self.bank.new_full((48, 2, pitch), -2)
        addr = 1 + torch.arange(layers * slots * 3, dtype=torch.int32, device=self.gpu)
        addr = addr.view(3, layers, slots).permute(1, 2, 0).contiguous()
        storage = state.new_full((addr.numel() + 2, UNIT_WORDS), -333)
        state[:layers, 0, :slots] = state.new_tensor(owners)
        state[:layers, 1, :slots] = 7
        for s, e in enumerate(owners):
            if e >= 0:
                storage[addr[:, s].long()] = self.bank[e]
        return addr, state, storage

    def check_cache(self, addr, state, storage):
        layers, slots, _ = addr.shape
        assert state[:, :, slots:].eq(-2).all() and storage[[0, -1]].eq(-333).all()
        for row, index in zip(state[:layers, 0, :slots], addr, strict=True):
            live = row >= 0
            owners = row[live].long()
            assert owners.unique().numel() == owners.numel()
            assert torch.equal(storage[index[live].long()], self.bank[owners])
