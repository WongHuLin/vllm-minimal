# SPDX-License-Identifier: Apache-2.0
"""MATH64 layer floors and four-slot tail loans. One KV page uses two 768 KiB units."""
import json
from pathlib import Path

import torch

LAYERS = 48
HALF = 24
UNIT_WORDS = 196608  # 768 KiB as int32


# Frozen expert_slot_floors from the original MATH64 native-options.json
# (SHA256 abe531c6f2a17522d0b53bdf5aa7448e9c0adc3d2ac640e5ba8e717df964c12a).
# The rows for batch sizes 31 through 128 are identical.
FLOORS = json.loads(Path(__file__).with_name("floors.json").read_text())


def _tail_moves(slots, floors, count, headroom):
    """Plan an entire loan before publishing it, merging tails in first-visit order."""
    if count > headroom:
        raise ValueError("Global expert floor reached")
    taken = [0] * LAYERS
    order = []
    while count > 0:
        eligible = (i for i in range(LAYERS) if slots[i] - taken[i] > floors[i])
        layer = min(eligible, key=lambda i: (taken[i], -slots[i], floors[i], i), default=None)
        if layer is None:
            raise ValueError("No eligible donor layer")
        if not taken[layer]:
            order.append(layer)
        # A full quantum releases 12 units, or six pages. Keep the excess free.
        n = min(4, slots[layer] - taken[layer] - floors[layer], headroom)
        taken[layer] += n
        headroom -= n
        count -= n
    return [(i, slots[i] - 1 - j) for i in order for j in range(taken[i])]


class Pool:
    def __init__(self, slots, base_pages):
        if type(base_pages) is not int or base_pages < 0:
            raise ValueError("kv_base_pages must be a nonnegative integer")
        if slots == 1 and not base_pages:
            raise ValueError("Pool needs space for one expert per layer and one KV page")
        self.stream = torch.cuda.current_stream()
        self.max_slots = slots
        self.slots = [slots] * LAYERS
        self.base_pages = base_pages
        # Only the original 128-slot banks have calibrated per-layer floors.
        self.floor = 96 if slots == 128 else 1
        self.capacity = base_pages + LAYERS * (slots - self.floor) * 3 // 2
        n = LAYERS * slots * 3
        self.storage = torch.empty((n + 2 * base_pages, 2, HALF, 16, 4, 128),
                                   dtype=torch.float16, device="cuda")
        self.arena = self.storage.view(torch.int32).view(-1, UNIT_WORDS)
        self.layer_ids = torch.arange(LAYERS, device="cuda", dtype=torch.int32)[:, None]
        self.page_ids = self.layer_ids[:, :0]
        # A layer that ever lent a slot may contain holes or remapped IDs.
        self.direct = [slots == 128] * LAYERS
        self.free = torch.arange(n, len(self.storage), device="cuda", dtype=torch.int32)
        self.pairs = self.free[:0].view(0, 2)
        self.history = []
        self.rows = []
        self.pages = None
        self.peak_pages = 0

        # Row 0 holds slot owners. Row 1 holds heat bits by expert ID, even when absent.
        pitch = 128
        self.state = torch.full((LAYERS, 2, pitch), -2, dtype=torch.int32, device="cuda")
        self.state[:, 0, :slots] = torch.arange(slots, device="cuda")
        self.state[:, 1].zero_()
        self.units = self.state.new_full((LAYERS, pitch, 3), -1)
        # Preserve contiguous W13 loads initially. Reclaimed slots may use
        # any three units and continue to use explicit unit addressing.
        ids = torch.arange(n, device="cuda", dtype=torch.int32).view(LAYERS, 3 * slots)
        self.units[:, :slots, :2] = ids[:, :2 * slots].view(LAYERS, slots, 2)
        self.units[:, :slots, 2] = ids[:, 2 * slots:]

    @property
    def used(self):
        return len(self.pairs)

    @property
    def borrowed(self):
        return len(self.history)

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
        self.rows = [[] for _ in range(batch)]
        self.peak_pages = 0

    def _borrow(self, count, batch_size):
        floors = FLOORS[min(batch_size, len(FLOORS)) - 1] if self.max_slots == 128 else [1] * LAYERS
        headroom = sum(self.slots) - LAYERS * self.floor
        moves = _tail_moves(self.slots, floors, count, headroom)
        layer, slot = torch.tensor(moves, device=self.units.device, dtype=torch.long).T
        free = torch.cat((self.free, self.units[layer, slot].flatten()))
        state, units = self.state.clone(), self.units.clone()
        state[layer, 0, slot] = -2
        units[layer, slot] = -1
        slots, direct = self.slots.copy(), self.direct.copy()
        for i, j in moves:
            slots[i] = j
            direct[i] = False
        return free, (state, units, slots, direct, self.history + moves)

    def _give_back(self, free):
        count = min(self.borrowed, free.numel() // 3)
        if count:
            # LIFO restores each bank's first missing tail slot first. A returned
            # slot owns three idle units but no expert until the next real fill.
            moves = self.history[-count:][::-1]
            layer, slot = torch.tensor(moves, device=free.device, dtype=torch.long).T
            state, units = self.state.clone(), self.units.clone()
            state[layer, 0, slot] = -1
            units[layer, slot] = free[:3 * count].view(count, 3)
            free = free[3 * count:]
            slots = self.slots.copy()
            for i, j in moves:
                slots[i] = j + 1
            self.state, self.units, self.slots, self.history = state, units, slots, self.history[:-count]
        self.free = free

    def reserve(self, lengths, *, batch_size=None):
        if batch_size is None:
            batch_size = len(lengths)
        if not 1 <= batch_size <= len(lengths):
            raise ValueError("Invalid scheduled batch size")
        counts = [(n + 15) // 16 for n in lengths]
        if len(counts) != len(self.rows) or any(n < max(1, len(r)) for n, r in zip(counts, self.rows)):
            raise ValueError("Only release() may remove KV pages")
        total = sum(counts)
        if total > self.capacity:
            raise ValueError(f"KV requires {total} pages, pool supports {self.capacity}")
        pos = self.used
        if total == pos and self.pages is not None:
            return self.pages
        rows, pairs, page_ids, free = self.rows, self.pairs, self.page_ids, self.free
        loan = None
        if total > pos:
            needed = 2 * (total - pos)
            if needed > free.numel():
                free, loan = self._borrow((needed - free.numel() + 2) // 3, batch_size)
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
            pairs = torch.cat((pairs, free[:needed].view(-1, 2)))
            start, width, phase = torch.tensor(spans, dtype=torch.int32, device=pairs.device).unbind(1)
            index = torch.arange(self.used, total, device=pairs.device, dtype=torch.int32)
            within = (self.layer_ids % HALF) * width + (index - start)
            unit = pairs[start + within // HALF, self.layer_ids // HALF]
            added = unit * (2 * HALF) + (within + phase) % HALF
            page_ids = torch.cat((page_ids, added), dim=1)
            free = free[needed:]
        width = max(counts)
        table = [r + [r[0]] * (width - len(r)) for r in rows]
        size = width * len(table)
        ids = torch.tensor(table, device=self.storage.device).flatten()
        ids = torch.nn.functional.pad(ids, (0, -size % 4))
        pages = page_ids.index_select(1, ids)[:, :size].view(LAYERS, -1, width)
        # Publish only after all metadata allocations succeeded. The actual KV
        # writes follow on the same stream, after every previous expert read.
        if loan is not None:
            self.state, self.units, self.slots, self.direct, self.history = loan
        self.rows, self.pairs, self.page_ids, self.free = rows, pairs, page_ids, free
        self.peak_pages = max(self.peak_pages, total)
        self.pages = pages
        return pages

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
        self._give_back(free)
        self.pairs = pairs[:len(live)]
        self.page_ids = page_ids
        self.pages = None
        self.rows = rows
