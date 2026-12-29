# SPDX-License-Identifier: Apache-2.0
"""V3 heat-based lending across layers, LRU within each layer. One unit holds 24 layers of one KV page."""
import torch

from .selection import Selection

LAYERS = 48
HALF = 24
UNIT_WORDS = 196608  # 768 KiB as int32


def _indices(layers, positions, device):
    # Pack both index arrays into a single asynchronous H2D copy.
    host = torch.tensor([layers, positions], dtype=torch.long, device='cpu',
                        pin_memory=device.type == 'cuda')
    return host.to(device, non_blocking=True).unbind(0)


class Pool:
    def __init__(self, slots, base_pages, min_avg_slots=None):
        if type(slots) is not int or not 1 <= slots <= 128:
            raise ValueError("gpu_expert_slots must be an integer in [1, 128]")
        if type(base_pages) is not int or base_pages < 0:
            raise ValueError("kv_base_pages must be a nonnegative integer")
        if min_avg_slots is None:
            # The current expert kernel indexes waves by first // slots.
            min_avg_slots = 1
        if type(min_avg_slots) is not int or not 1 <= min_avg_slots <= slots:
            raise ValueError("min_avg_slots must be between 1 and gpu_expert_slots")
        if slots == min_avg_slots and not base_pages:
            raise ValueError("Pool needs space for at least one KV page")
        self.stream = torch.cuda.current_stream()
        self.max_slots = slots
        self.slots = [slots] * LAYERS
        self.base_pages = base_pages
        self.capacity = base_pages + LAYERS * (slots - min_avg_slots) * 3 // 2
        n = LAYERS * slots * 3
        self.storage = torch.empty((n + 2 * base_pages, 2, HALF, 16, 4, 128),
                                   dtype=torch.float16, device="cuda")
        self.arena = self.storage.view(torch.int32).view(-1, UNIT_WORDS)
        self.layer_ids = torch.arange(LAYERS, device="cuda", dtype=torch.int32)[:, None]
        self.page_ids = self.layer_ids[:, :0]
        # A layer that ever lent a slot may contain holes or remapped IDs.
        self.direct = [slots == 128] * LAYERS
        self.selection = Selection(self.storage.device)
        self.history = []
        self.free = torch.arange(n, len(self.storage), device="cuda", dtype=torch.int32)
        self.pairs = self.free[:0].view(0, 2)
        self.borrowed = 0
        self.rows = []
        self.pages = None
        self.peak_pages = 0

        # Padded per-layer rows keep all native operands 16-byte aligned.
        pitch = (slots + 3) // 4 * 4
        self.state = torch.full((LAYERS, 2, pitch), -2, dtype=torch.int32, device="cuda")
        self.state[:, 0, :slots] = torch.arange(slots, device="cuda")
        self.state[:, 1, :slots].zero_()
        self.units = self.state.new_full((LAYERS, pitch, 3), -1)
        # Preserve contiguous W13 loads initially. Reclaimed slots may use
        # any three units and continue to use explicit unit addressing.
        ids = torch.arange(n, device="cuda", dtype=torch.int32).view(LAYERS, 3 * slots)
        self.units[:, :slots, :2] = ids[:, :2 * slots].view(LAYERS, slots, 2)
        self.units[:, :slots, 2] = ids[:, 2 * slots:]

    @property
    def used(self):
        return len(self.pairs)

    def install(self, layer, down, weights):
        s = self.max_slots
        start = (3 * layer + (2 if down else 0)) * s
        data = weights[:s].view(-1, UNIT_WORDS)
        self.arena.narrow(0, start, data.size(0)).copy_(data)

    def layer(self, i):
        return self.units[i, :self.slots[i]], self.state[i], self.arena, self.direct[i]

    def begin(self, batch):
        if self.rows or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Use one batch at a time on the pool's CUDA stream")
        self.selection.begin(batch)
        self.rows = [[] for _ in range(batch)]
        self.peak_pages = 0

    def admit(self, count):
        """Append new requests with no inherited heat, before reserve()."""
        if type(count) is not int or count < 1:
            raise ValueError("Expected a positive request count")
        rows = self.rows + [[] for _ in range(count)]
        heat = self.selection.resize(list(range(len(self.rows))), count)
        self.rows, self.selection.heat, self.pages = rows, heat, None

    def _borrow(self, count):
        if count == 0:
            return
        donors = self.selection.choose(count, self.slots, self.state, self.used == 0)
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

    def reserve(self, lengths):
        # Metadata tensors are published by rebinding. Restore them on a failed
        # allocation; no scheduled KV write has occurred at this point.
        if self.pages is not None and len(lengths) == len(self.rows) and all(
                (n + 15) // 16 == len(row) and row for n, row in zip(lengths, self.rows)):
            return self.pages
        before = vars(self).copy()
        try:
            return self._reserve(lengths)
        except Exception:
            vars(self).update(before)
            raise

    def _reserve(self, lengths):
        counts = [(n + 15) // 16 for n in lengths]
        if len(counts) != len(self.rows) or any(n < max(1, len(r)) for n, r in zip(counts, self.rows)):
            raise ValueError("Only release() may remove KV pages")
        total = sum(counts)
        if total > self.capacity:
            raise ValueError(f"KV requires {total} pages, pool supports {self.capacity}")
        pos = self.used
        if total > pos:
            needed = 2 * (total - pos)
            if needed > self.free.numel():
                self._borrow((needed - self.free.numel() + 2) // 3)
            # Newly allocated pages of a request share a lifetime. Within
            # each 24-layer group, place its successive pages side by side.
            rows, spans = [], []
            for row, count in zip(self.rows, counts):
                width = count - len(row)
                rows.append(row + list(range(pos, pos + width)))
                # A one-page append owns two complete units. Rotate their
                # layer offsets across pages without touching any existing KV.
                # Keep consecutive prefill pages packed as before.
                phase = len(row) % HALF if width == 1 else 0
                spans.extend([(pos, width, phase)] * width)
                pos += width
            pairs = torch.cat((self.pairs, self.free[:needed].view(-1, 2)))
            start, width, phase = torch.tensor(spans, dtype=torch.int32, device=pairs.device).unbind(1)
            index = torch.arange(self.used, total, device=pairs.device, dtype=torch.int32)
            within = (self.layer_ids % HALF) * width + (index - start)
            unit = pairs[start + within // HALF, self.layer_ids // HALF]
            added = unit * (2 * HALF) + (within + phase) % HALF
            self.page_ids = torch.cat((self.page_ids, added), dim=1)
            self.free = self.free[needed:]
            self.rows, self.pairs = rows, pairs
            self.peak_pages = max(self.peak_pages, total)
            self.pages = None
        if self.pages is None:
            width = max(counts)
            table = [r + [r[0]] * (width - len(r)) for r in self.rows]
            size = width * len(table)
            ids = torch.tensor(table, device=self.storage.device).flatten()
            ids = torch.nn.functional.pad(ids, (0, -size % 4))
            pages = self.page_ids.index_select(1, ids)
            self.pages = pages[:, :size].view(LAYERS, -1, width)
        return self.pages

    def release(self, keep):
        if len(set(keep)) != len(keep) or any(i < 0 or i >= len(self.rows) for i in keep):
            raise ValueError("Invalid live request indices")
        # Reorder only page IDs. Even an early EOS never relocates live KV.
        rows, live = [], []
        for i in keep:
            start = len(live)
            live.extend(self.rows[i])
            rows.append(list(range(start, len(live))))
        if live:
            dead = sorted(set(range(self.used)).difference(live))
            ids = torch.tensor(live + dead, device=self.storage.device)
            pairs = self.pairs.index_select(0, ids)
            page_ids = self.page_ids.index_select(1, ids[:len(live)])
        else:
            pairs = self.pairs
            page_ids = self.layer_ids[:, :0]
        free = torch.cat((self.free, pairs[len(live):].flatten()))
        heat = self.selection.resize(keep)
        self._give_back(free)
        self.selection.heat = heat
        self.pairs = pairs[:len(live)]
        self.page_ids = page_ids
        self.pages = None
        self.rows = rows
