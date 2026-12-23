"""Experimental per-layer lending. V2 owns all KV addressing and storage."""
import torch
from vmini.pool import Pool, LAYERS


def _indices(layers, positions, device):
    # Pack both index arrays into a single asynchronous H2D copy.
    host = torch.tensor([layers, positions], dtype=torch.long, device='cpu',
                        pin_memory=device.type == 'cuda')
    return host.to(device, non_blocking=True).unbind(0)


class BPool(Pool):
    def __init__(self, slots, base_pages, chooser):
        super().__init__(slots, base_pages)
        self.chooser = chooser
        self.history = []
        self.direct = [slots == 128] * LAYERS

    def layer(self, i):
        return self.units[i, :self.slots[i]], self.state[i], self.arena, self.direct[i]

    def _borrow(self, count):
        if count == 0:
            return
        donors = self.chooser(count, self.slots, self.state, self.used == 0)
        if len(donors) != count:
            raise ValueError("Wrong number of donors")
        slots, direct = self.slots.copy(), self.direct.copy()
        positions = []
        for i in donors:
            if not 0 <= i < LAYERS or slots[i] <= 1:
                raise ValueError("Invalid donor")
            positions.append(self.slots[i] - slots[i])
            slots[i] -= 1
            direct[i] = False
        history = self.history + donors
        owner, age = self.state.unbind(1)
        score = age.masked_fill(owner == -1, torch.iinfo(age.dtype).max)
        rank = score.flip(1).argsort(dim=1, descending=True, stable=True)
        layer, pos = _indices(donors, positions, age.device)
        slot = rank.size(1) - 1 - rank[layer, pos]
        released = self.units[layer, slot].flatten()
        state = self.state.clone()
        state[layer, :, slot] = -2
        order = (state[:, 0] == -2).int().argsort(dim=1, stable=True)
        state = state.gather(2, order[:, None, :].expand_as(state))
        units = self.units.gather(1, order[:, :, None].expand_as(self.units))
        units.masked_fill_((state[:, 0] == -2).unsqueeze(2), -1)
        free = torch.cat((self.free, released))
        self.units, self.state, self.slots, self.free = units, state, slots, free
        self.history, self.borrowed, self.direct = history, len(history), direct

    def _give_back(self, free):
        count = min(self.borrowed, free.numel() // 3)
        if count:
            slots = self.slots.copy()
            history = self.history[:-count]
            layers = self.history[-count:][::-1]
            positions = []
            for i in layers:
                positions.append(slots[i])
                slots[i] += 1
            layer, slot = _indices(layers, positions, free.device)
            state, units = self.state.clone(), self.units.clone()
            state[layer, :, slot] = -1
            units[layer, slot] = free[:3 * count].view(count, 3)
            free = free[3 * count:]
            self.units, self.state, self.slots = units, state, slots
            self.history, self.borrowed = history, len(history)
        self.free = free
