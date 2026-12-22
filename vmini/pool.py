# SPDX-License-Identifier: Apache-2.0
"""One fixed allocation shared by all expert weights and paged KV."""
import torch

# One page per layer is 2 * 16 * 4 * 128 FP16 values. One INT4 expert
# occupies 48 such pages in the W13 bank and 24 in the W2 bank.
UP, DOWN = 48, 24
PER_SLOT = UP + DOWN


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
        # Physical page IDs never change when another tail slot is lent.
        self.order = list(range(n, n + base_pages))
        for i in reversed(range(1, slots)):
            self.order.extend(range(i * UP, (i + 1) * UP))
            start = slots * UP + i * DOWN
            self.order.extend(range(start, start + DOWN))
        self.pages = None
        self.rows = []
        self.used = self.peak_pages = 0

    def weights(self, i):
        up, down = self.storage[i, :self.max_slots * PER_SLOT].split(
            [self.max_slots * UP, self.max_slots * DOWN])
        return (up.view(torch.int32).view(-1, 128, 3072)[:self.slots],
                down.view(torch.int32).view(-1, 48, 4096)[:self.slots])

    def begin(self, batch):
        if self.rows or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Use one batch at a time on the pool's CUDA stream")
        self.rows = [[] for _ in range(batch)]
        self.peak_pages = 0

    def _resize(self, pages):
        if pages > len(self.order):
            raise ValueError(f"KV requires {pages} pages, pool supports {len(self.order)}")
        missing = max(0, pages - self.base_pages)
        target = self.max_slots - (missing + PER_SLOT - 1) // PER_SLOT
        if target != self.slots:
            # Copy only retained metadata. A returned KV page contains no
            # valid expert, even when capacity has returned to 128 slots.
            keep = min(self.slots, target)
            states = self.buffers[1 - self.index, :, :2 * target].view(48, 2, target)
            states[:, :, :keep].copy_(self.state[:, :, :keep])
            states[:, :, keep:].fill_(-1)
            self.index = 1 - self.index
            self.state = states
            self.slots = target
            for i, layer in enumerate(self.layers):
                up, down = self.weights(i)
                layer.w13 = up, layer.w13[1]
                layer.w2 = down, layer.w2[1]
                layer.cache = (*layer.cache[:2], states[i])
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
                row.extend(self.order[next_page:end])
                next_page = end
        if self.pages is None:
            width = max(counts)
            table = [r + [r[0]] * (width - len(r)) for r in self.rows]
            self.pages = torch.tensor(table, dtype=torch.int32, device=self.storage.device)
        return self.pages

    def release(self, keep):
        # Only on EOS: move live tail pages into holes before reclaiming the
        # suffix. Copies and subsequent refills share one stream, no scratch KV.
        if len(set(keep)) != len(keep) or any(i < 0 or i >= len(self.rows) for i in keep):
            raise ValueError("Invalid live request indices")
        rows = [self.rows[i] for i in keep]
        live = {p for row in rows for p in row}
        prefix = set(self.order[:len(live)])
        holes = iter(sorted(prefix - live))
        for row in rows:
            for i, src in enumerate(row):
                if src not in prefix:
                    dst = next(holes)
                    self.storage[:, dst].copy_(self.storage[:, src])
                    row[i] = dst
        self.rows = rows
        self._resize(len(live))
        self.pages = None
