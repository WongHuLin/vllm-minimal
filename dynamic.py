"""Request-ID adapter for V2/V3. Call select(ids, offsets) before each _step."""
import torch
from vmini.pool import Pool
from bpool import BPool


class _Dynamic:
    def begin(self, batch=0):
        if batch:
            raise ValueError("Start empty, then select the first batch")
        super().begin(0)
        self.ids, self.lengths = [], []
        self._pending = None

    def drop(self, ids):
        dead = set(ids)
        if len(dead) != len(ids) or not dead.issubset(self.ids):
            raise ValueError("Unknown or duplicate released ID")
        if dead:
            self.release([i for i, rid in enumerate(self.ids) if rid not in dead])

    def release(self, keep):
        super().release(keep)
        self.ids = [self.ids[i] for i in keep]
        self.lengths = [self.lengths[i] for i in keep]
        self._pending = None

    def select(self, ids, offsets):
        # Append new rows only in reserve(), after capacity validation.
        ids, offsets = list(ids), list(offsets)
        self._pending = None
        if not ids or len(ids) != len(offsets) or len(set(ids)) != len(ids):
            raise ValueError("Invalid scheduled IDs")
        if ids == self.ids:
            if offsets != self.lengths:
                raise ValueError("KV offset mismatch")
            self._pending = (ids, offsets, None)
            return
        positions = {rid:i for i, rid in enumerate(self.ids)}
        indices = []
        for rid, offset in zip(ids, offsets):
            i = positions.setdefault(rid, len(positions))
            if offset != (self.lengths[i] if i < len(self.ids) else 0):
                raise ValueError("KV offset mismatch")
            indices.append(i)
        self._pending = (list(positions), offsets, indices)

    def reserve(self, lengths):
        if self._pending is None:
            raise RuntimeError("Missing select() before _step")
        ids, offsets, indices = self._pending
        self._pending = None
        if len(offsets) != len(lengths) or any(n <= start for n, start in zip(lengths, offsets)):
            raise ValueError("Empty or inconsistent query lengths")
        if indices is None:
            target = list(lengths)
        else:
            target = self.lengths.copy() + [0] * (len(ids)-len(self.ids))
            for i, n in zip(indices, lengths):
                target[i] = n
        if sum((n+15)//16 for n in target) > self.capacity:
            raise ValueError("Insufficient KV pages")
        # V2 and BPool publish allocations by rebinding tensors, so references
        # suffice to roll back a synchronous exception without copying GPU data.
        old = vars(self).copy()
        try:
            if len(self.rows) < len(ids):
                self.rows = self.rows + [[] for _ in range(len(ids)-len(self.rows))]
            table = super().reserve(target)
            if indices is not None:
                if indices == list(range(len(indices))):
                    table = table[:, :len(indices)]
                else:
                    # Copy only scheduled page rows, preserving per-layer alignment.
                    n = len(indices)
                    rows = indices + [0] * (-n % 4)
                    order = torch.tensor(rows, dtype=torch.long, device='cpu',
                                         pin_memory=table.is_cuda).to(table.device, non_blocking=True)
                    table = table.index_select(1, order)[:, :n]
            self.ids, self.lengths = ids, target
            return table
        except Exception:
            vars(self).update(old)
            raise


class DPool(_Dynamic, Pool):
    pass


class DBPool(_Dynamic, BPool):
    pass
