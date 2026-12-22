# SPDX-License-Identifier: Apache-2.0
"""One fixed allocation shared by all expert weights and paged KV."""
import torch
import triton
import triton.language as tl

# One page per layer is 2 * 16 * 4 * 128 FP16 values. One INT4 expert
# occupies 48 such pages in the W13 bank and 24 in the W2 bank.
UP, DOWN = 48, 24
PER_SLOT = UP + DOWN


@triton.jit
def _compact_kv(storage, pages, pairs, layer_stride, page_stride):
    # Only live KV pages move on early EOS. Sources and holes are disjoint.
    layer, pair = tl.program_id(0), tl.program_id(1)
    table = pages + layer * page_stride
    src = tl.load(table + tl.load(pairs + pair * 2))
    dst = tl.load(table + tl.load(pairs + pair * 2 + 1))
    base = storage + layer.to(tl.int64) * layer_stride
    ix = tl.program_id(2) * 1024 + tl.arange(0, 1024)
    tl.store(base + dst * 8192 + ix, tl.load(base + src * 8192 + ix))


class Pool:
    def __init__(self, slots, base_pages):
        if type(base_pages) is not int or base_pages < 0:
            raise ValueError("kv_base_pages must be a nonnegative integer")
        if slots == 1 and not base_pages:
            raise ValueError("Pool needs space for one expert and one KV page")
        self.max_slots = self.slots = slots
        self.base_pages = base_pages
        self.stream = torch.cuda.current_stream()
        n = slots * PER_SLOT
        self.storage = torch.empty((48, n + base_pages, 2, 16, 4, 128),
                                   dtype=torch.float16, device="cuda")
        self.cache = self.storage.transpose(1, 2)
        # Each layer needs contiguous [2, slots] metadata at a 16-byte
        # aligned address, even with odd slot counts. Swap buffers on resize.
        pitch = (2 * slots + 3) // 4 * 4
        self.buffers = torch.empty((2, 48, pitch), dtype=torch.int32, device="cuda")
        self.index = 0
        self.state = self.buffers[0, :, :2 * slots].view(48, 2, slots)
        self.state[:, 0] = torch.arange(slots, device="cuda")
        self.state[:, 1].zero_()
        # Each row is a permutation: the active prefix belongs to MoE,
        # the suffix is a stack of physical slots on loan to KV.
        self.physical = torch.empty((48, (slots + 3) // 4 * 4), device="cuda",
                                    dtype=torch.int32)[:, :slots]
        self.physical[:] = torch.arange(slots, device="cuda")
        self.capacity = base_pages + (slots - 1) * PER_SLOT
        ids = torch.arange(n, device="cuda", dtype=torch.int32)
        self.slot_pages = torch.cat((ids[:slots * UP].view(slots, UP),
                                     ids[slots * UP:].view(slots, DOWN)), 1)
        self.page_map = torch.empty((48, self.capacity), device="cuda", dtype=torch.int32)
        self.page_map[:, :base_pages] = torch.arange(n, n + base_pages, device="cuda")
        self.pages = None
        self.rows = []
        self.used = self.peak_pages = 0

    def weights(self, i):
        up, down = self.storage[i, :self.max_slots * PER_SLOT].split(
            [self.max_slots * UP, self.max_slots * DOWN])
        return (up.view(torch.int32).view(-1, 128, 3072),
                down.view(torch.int32).view(-1, 48, 4096))

    def begin(self, batch):
        if self.rows or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Use one batch at a time on the pool's CUDA stream")
        self.rows = [[] for _ in range(batch)]
        self.peak_pages = 0

    def _shrink(self, states):
        # Keep MRU experts per layer. Empty slots lose first. With equal
        # ages, keep the same logical slot order as the original LRU policy.
        target = states.size(2)
        age = self.state[:, 1].masked_fill(self.state[:, 0] < 0, torch.iinfo(torch.int32).max)
        order = age.argsort(dim=1, stable=True)
        count = min(target, self.slots - target)
        # There are exactly as many surviving tail entries as prefix holes.
        # Pair them first; any remaining pairs have dst >= target and are ignored.
        src = order[:, :target].sort(descending=True).values[:, :count]
        dst = order[:, target:].sort().values[:, :count]
        mapping = torch.arange(self.slots, device=states.device).repeat(48, 1)
        mapping.scatter_(1, dst, src)
        torch.gather(self.state, 2, mapping[:, None, :target].expand_as(states), out=states)
        # Reassign indices only. Keep prior loans intact, add the coldest
        # victim first, and make exactly its W13/W2 pages available to KV.
        mapping[:, target:] = order[:, target:]
        slots = self.physical[:, :self.slots]
        remap = slots.gather(1, mapping)
        victims = remap[:, target:].flip(1)
        start = self.base_pages + (self.max_slots - self.slots) * PER_SLOT
        end = start + victims.size(1) * PER_SLOT
        self.page_map[:, start:end] = self.slot_pages[victims.long()].flatten(1)
        slots.copy_(remap)

    def _resize(self, pages):
        if pages > self.capacity:
            raise ValueError(f"KV requires {pages} pages, pool supports {self.capacity}")
        missing = max(0, pages - self.base_pages)
        target = self.max_slots - (missing + PER_SLOT - 1) // PER_SLOT
        if target != self.slots:
            states = self.buffers[1 - self.index, :, :2 * target].view(48, 2, target)
            if target < self.slots:
                self._shrink(states)
            else:
                # Returned KV pages are empty slots until the next expert fill.
                states[:, :, :self.slots].copy_(self.state)
                states[:, :, self.slots:].fill_(-1)
            self.index = 1 - self.index
            self.state = states
            self.slots = target
            for i, layer in enumerate(self.layers):
                layer.cache = (*layer.cache[:2], states[i], self.physical[i, :target])
        self.used = pages
        self.peak_pages = max(self.peak_pages, pages)

    def reserve(self, lengths):
        counts = [(n + 15) // 16 for n in lengths]
        if len(counts) != len(self.rows) or any(n < max(1, len(r)) for n, r in zip(counts, self.rows)):
            raise ValueError("Only release() may remove KV pages")
        total = sum(counts)
        if total != self.used:
            next_page = self.used
            self._resize(total)
            self.pages = None
            for row, count in zip(self.rows, counts):
                end = next_page + count - len(row)
                row.extend(range(next_page, end))
                next_page = end
        if self.pages is None:
            width = max(counts)
            table = [r + [r[0]] * (width - len(r)) for r in self.rows]
            # Each layer can donate a different slot. Keep its FA2 table
            # contiguous and aligned even for an odd number of entries.
            size = width * len(table)
            ids = torch.tensor(table, device=self.storage.device).flatten()
            ids = torch.nn.functional.pad(ids, (0, -size % 4))
            self.pages = self.page_map.index_select(1, ids)[:, :size].view(48, -1, width)
        return self.pages

    def release(self, keep):
        # Only on EOS: move live tail pages into holes before reclaiming the
        # suffix. Copies and subsequent refills share one stream, no scratch KV.
        if len(set(keep)) != len(keep) or any(i < 0 or i >= len(self.rows) for i in keep):
            raise ValueError("Invalid live request indices")
        rows = [self.rows[i].copy() for i in keep]
        live = {p for row in rows for p in row}
        prefix = set(range(len(live)))
        holes = iter(sorted(prefix - live))
        moves = []
        for row in rows:
            for i, src in enumerate(row):
                if src not in prefix:
                    dst = next(holes)
                    moves.append((src, dst))
                    row[i] = dst
        if moves:
            pairs = torch.tensor(moves, device=self.storage.device, dtype=torch.int32)
            words = self.storage.view(torch.int32)
            _compact_kv[(48, len(moves), 8)](words, self.page_map, pairs,
                                             words.stride(0), self.page_map.stride(0))
        self._resize(len(live))
        self.rows = rows
        self.pages = None
