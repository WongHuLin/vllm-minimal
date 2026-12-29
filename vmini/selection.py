# SPDX-License-Identifier: Apache-2.0
"""Request-local EMA and V3's wave-constrained donor quote."""
import torch


class Selection:
    def __init__(self, device):
        self.last = torch.full((48, 128), -1, dtype=torch.int32, device=device)
        self.heat = torch.empty((48, 0, 128), dtype=torch.float32, device=device)
        self.device = torch.empty((6144, 3), dtype=torch.int32, device=device)
        self.host = torch.empty((6144, 3), dtype=torch.int32, device="cpu", pin_memory=True)
        self.step = 0

    def begin(self, batch):
        self.heat = self.heat.new_zeros((48, batch, 128))
        self.last.fill_(-1)
        self.step = 0

    def resize(self, keep, added=0):
        """Return survivor heat in request order and zero rows for new admissions."""
        if not keep:
            return self.heat.new_zeros((48, added, 128))
        index = torch.tensor(keep, device=self.heat.device, dtype=torch.long)
        kept = self.heat.index_select(1, index)
        if added:
            kept = torch.cat((kept, kept.new_zeros((48, added, 128))), dim=1)
        return kept

    def choose(self, count, slots, state, prefill):
        if prefill:
            return [i % 48 for i in range(count)]
        # Match V3's uniform-residency wave count. floor <= avg, hence
        # sum(max(0, s - floor) for s in slots) >= count even for skewed layers.
        # This only ranks feasible donors; it cannot refuse a physical loan.
        width = min(self.heat.size(1) * 8, 128)
        avg = (sum(slots) - count) // 48
        waves = (width + avg - 1) // avg
        floor = (width + waves - 1) // waves
        sizes = torch.tensor(slots, dtype=torch.int32, device="cpu")
        donors = torch.empty(count, dtype=torch.int32, device="cpu")
        torch.ops.vmini.choose_layers(self.heat, self.last, state, self.device, self.host,
                                      sizes, donors, floor)
        return donors.tolist()
