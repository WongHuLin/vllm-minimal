# SPDX-License-Identifier: Apache-2.0
"""Global LRU over packed experts. One unit holds 24 layers of one KV page."""
import torch

LAYERS = 48
HALF = 24
UNIT_WORDS = 196608  # 768 KiB as int32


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
        self.capacity = base_pages + LAYERS * (slots - 1) * 3 // 2
        n = LAYERS * slots * 3
        self.storage = torch.empty((n + 2 * base_pages, HALF, 2, 16, 4, 128),
                                   dtype=torch.float16, device="cuda")
        self.arena = self.storage.view(torch.int32).view(-1, UNIT_WORDS)
        # Every layer addresses the same arena through its own FA2 page IDs.
        kv = self.storage.flatten(0, 1).transpose(0, 1)
        self.cache = kv.expand(LAYERS, *kv.shape)
        self.free = torch.arange(n, len(self.storage), device="cuda", dtype=torch.int32)
        self.pairs = self.free[:0].view(0, 2)
        self.loans = []
        self.step = 0
        self.rows = []
        self.pages = None
        self.used = self.peak_pages = 0

        # Padded per-layer rows keep all native operands 16-byte aligned.
        self.pitch = (slots + 3) // 4 * 4
        self.state = torch.full((LAYERS, 2, self.pitch), -2, dtype=torch.int32, device="cuda")
        self.state[:, 0, :slots] = torch.arange(slots, device="cuda")
        self.state[:, 1, :slots].zero_()
        self.units = self.state.new_full((LAYERS, self.pitch, 3), -1)
        self.units[:, :slots] = torch.arange(n, device="cuda").view(LAYERS, 3, slots).transpose(1, 2)
        self.up = self.units[:, :, :2].contiguous()
        self.down = self.units[:, :, 2:].contiguous()

    def install(self, layer, down, weights):
        # The two halves of a Marlin-packed W13 are intentionally separated.
        s = self.max_slots
        start = (3 * layer + (2 if down else 0)) * s
        data = weights[:s].view(s, -1, UNIT_WORDS).transpose(0, 1)
        self.arena.narrow(0, start, data.size(0) * s).view_as(data).copy_(data)
        return (self.down if down else self.up)[layer, :s]

    def begin(self, batch):
        if self.rows or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Use one batch at a time on the pool's CUDA stream")
        self.rows = [[] for _ in range(batch)]
        self.peak_pages = 0

    def _commit(self, units, state, counts, loans):
        up, down = units[:, :, :2].contiguous(), units[:, :, 2:].contiguous()
        views = [(up[i, :n], down[i, :n], state[i]) for i, n in enumerate(counts)]
        self.units, self.state, self.slots, self.loans = units, state, counts, loans
        self.up, self.down = up, down
        for layer, (a, b, meta) in zip(self.layers, views):
            layer.w13 = a, layer.w13[1]
            layer.w2 = b, layer.w2[1]
            layer.cache = (*layer.cache[:2], meta, self.arena)

    def _borrow(self, count):
        # -2 is outside the live prefix, -1 is a returned, still empty slot.
        owner, age = self.state.unbind(1)
        score = age.masked_fill(owner == -1, 1000000001)
        # Protect exactly one MRU slot per layer for multi-wave execution.
        protect = score.masked_fill(owner == -2, 1000000002).argmin(1, keepdim=True)
        score.scatter_(1, protect, -3)
        # Break ties by decreasing slot then increasing layer, spreading cold starts.
        ranked = score.flip(1).T.flatten().argsort(descending=True, stable=True)[:count]
        layer, slot = ranked % LAYERS, self.pitch - 1 - ranked // LAYERS
        released = self.units[layer, slot].flatten()
        counts, loans = self.slots.copy(), self.loans.copy()
        # Rank loans across different borrow steps by last use, not raw age.
        # Only selected layer IDs and ages are read back at a resize.
        selected = torch.stack((layer, score[layer, slot]), dim=1)
        for i, idle in selected.tolist():
            counts[i] -= 1
            last = -float("inf") if idle > 1000000000 else self.step - idle
            loans.append((last, i))
        loans.sort(key=lambda item: item[0])
        # Compact metadata, never the actual weights.
        state = self.state.clone()
        state[layer, :, slot] = -2
        order = (state[:, 0] == -2).int().argsort(dim=1, stable=True)
        state = state.gather(2, order[:, None, :].expand_as(state))
        units = self.units.gather(1, order[:, :, None].expand_as(self.units))
        units.masked_fill_((state[:, 0] == -2).unsqueeze(2), -1)
        free = torch.cat((self.free, released))
        self._commit(units, state, counts, loans)
        self.free = free

    def _give_back(self, free):
        count = min(len(self.loans), free.numel() // 3)
        if count:
            counts = self.slots.copy()
            # Return capacity to the donors with the most recent use first.
            dest = []
            for _, i in reversed(self.loans[-count:]):
                dest.append((i, counts[i]))
                counts[i] += 1
            layer, slot = torch.tensor(dest, device=free.device).unbind(1)
            state, units = self.state.clone(), self.units.clone()
            # Any three idle units can form a new slot, regardless of origin.
            state[layer, :, slot] = -1
            units[layer, slot] = free[:3 * count].view(count, 3)
            free = free[3 * count:]
            self._commit(units, state, counts, self.loans[:-count])
        self.free = free

    def reserve(self, lengths):
        counts = [(n + 15) // 16 for n in lengths]
        if len(counts) != len(self.rows) or any(n < max(1, len(r)) for n, r in zip(counts, self.rows)):
            raise ValueError("Only release() may remove KV pages")
        total = sum(counts)
        if total > self.capacity:
            raise ValueError(f"KV requires {total} pages, pool supports {self.capacity}")
        if total > self.used:
            needed = 2 * (total - self.used)
            if needed > self.free.numel():
                self._borrow((needed - self.free.numel() + 2) // 3)
            self.pairs = torch.cat((self.pairs, self.free[:needed].view(-1, 2)))
            self.free = self.free[needed:]
            pos = self.used
            for row, count in zip(self.rows, counts):
                end = pos + count - len(row)
                row.extend(range(pos, end))
                pos = end
            self.used = total
            self.peak_pages = max(self.peak_pages, total)
            self.pages = None
        if self.pages is None:
            width = max(counts)
            table = [r + [r[0]] * (width - len(r)) for r in self.rows]
            size = width * len(table)
            ids = torch.tensor(table, device=self.storage.device).flatten()
            ids = torch.nn.functional.pad(ids, (0, -size % 4))
            # Each unit supplies 24 consecutive layer pages; retain aligned rows.
            units = self.pairs.index_select(0, ids).T
            offset = torch.arange(HALF, dtype=torch.int32, device=ids.device)
            pages = units[:, None, :] * HALF + offset[None, :, None]
            self.pages = pages.reshape(LAYERS, -1)[:, :size].view(LAYERS, -1, width)
        self.step += 1
        return self.pages

    def release(self, keep):
        if len(set(keep)) != len(keep) or any(i < 0 or i >= len(self.rows) for i in keep):
            raise ValueError("Invalid live request indices")
        # Reorder only page IDs. Even an early EOS never relocates live KV.
        live = [j for i in keep for j in self.rows[i]]
        if live:
            dead = sorted(set(range(self.used)).difference(live))
            ids = torch.tensor(live + dead, device=self.storage.device)
            pairs = self.pairs.index_select(0, ids)
        else:
            pairs = self.pairs
        free = torch.cat((self.free, pairs[len(live):].flatten()))
        self._give_back(free)
        self.pairs = pairs[:len(live)]
        self.used = len(live)
        self.pages = None
        pos, rows = 0, []
        for i in keep:
            end = pos + len(self.rows[i])
            rows.append(list(range(pos, end)))
            pos = end
        self.rows = rows
