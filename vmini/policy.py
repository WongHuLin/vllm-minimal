# SPDX-License-Identifier: Apache-2.0
"""Compute-aware KV admission. Only the selected capacity reaches the live FIFO."""
import os
from concurrent.futures import ThreadPoolExecutor
from math import ceil, isfinite

import numpy as np

from .cost import Predictor
from .scheduler import BATCH, PAGE, ROWS


class Frame:
    """Host copies complete at the same fence as the greedy token readback."""

    def __init__(self, pitch):
        import torch

        def pinned(*shape, dtype=torch.int32):
            return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)

        self.state = pinned(48, 2, pitch)
        self.last = pinned(48, 128)
        self.heat = pinned(48 * BATCH * 128, dtype=torch.float32)
        self.ids = ()

    def stage(self, pool, ids, decode):
        self.ids, self.slots, self.decode = tuple(ids), tuple(pool.slots), decode
        self.state.copy_(pool.state, non_blocking=True)
        self.last.copy_(pool.selection.last, non_blocking=True)
        heat = pool.selection.heat
        self.heat[:heat.numel()].view_as(heat).copy_(heat, non_blocking=True)

    def columns(self, ids):
        heat = self.heat.numpy()[:48 * len(self.ids) * 128].reshape(48, -1, 128)
        if ids == self.ids:
            return heat
        return np.ascontiguousarray(heat[:, [self.ids.index(i) for i in ids]])


def _bind(predictor, current, previous, ids, slots, history=None):
    # EOS may have restored slots and removed heat columns since stage().
    state = current.state.numpy()
    if current.slots != slots:
        state = state.copy()
        for layer, (old, new) in enumerate(zip(current.slots, slots)):
            state[layer, 0, old:new] = -1
            state[layer, 1, old:new] = 0
    heat = current.columns(ids)
    recent = None
    if current.decode and all(i in previous.ids for i in ids):
        # Invert one EMA update only on pure decode rows (one top-8 per row).
        diff = heat - np.float32(0.9170040432) * previous.columns(ids)
        mask = (diff > .5).astype(np.uint8)
        if np.all(mask.sum(axis=2) == 8):
            recent = mask
    predictor.snapshot(slots, state, heat, current.last.numpy(), recent, ids, history)


def _pin(team):
    first, sibling = team
    os.sched_setaffinity(0, range(first + sibling, first + sibling + 32))


class ComputePolicy:
    """One worker per session. The next decision always sees the previous feedback."""

    def __init__(self, pool, team):
        self.full, self.base, self.total = pool.capacity, pool.base_pages, sum(pool.slots)
        self.predictor = Predictor()
        # Two read-only frames in use during calibration, one for the next write.
        self.frames = [Frame(pool.state.size(-1)) for _ in range(3)]
        self.worker = ThreadPoolExecutor(1, initializer=_pin, initargs=(team,))
        self.samples, self.scales = [0, 0], [1., 1.]
        self.outputs = self.ends = self.prompt_rows = 0
        self.prompt_ms = 0.
        self.pending = self.nominal = None
        self.forced = self.compared = self.deferred = 0

    def close(self):
        try:
            self.join()
        finally:
            self.worker.shutdown()

    def stage(self, pool, ids, decode):
        frame = self.frames.pop(0)
        frame.stage(pool, ids, decode)
        self.frames.append(frame)

    def join(self):
        task, self.pending = self.pending, None
        if task is not None:
            self.nominal = task.result()

    def _cost(self, ids, lengths, running, pages, contexts, cache):
        slots = self.total - (2 * max(0, pages - self.base) + 2) // 3
        key = (ids, lengths, running, slots)
        if key not in cache:
            cache[key] = self.predictor.estimate(*key)
        # A10 non-MoE intercept and context slope, in milliseconds.
        return cache[key] + (5.27 + .000243642494 * sum(contexts))

    def _single(self, view, step):
        _bind(self.predictor, *view)
        return self._cost(step.ids, step.lengths, step.running_ids, step.used, step.contexts, {})

    def _score(self, steps, extra):
        if not steps:
            return 0., None
        cache = {}
        elapsed = 0.
        for i, step in enumerate(steps):
            ms = self._cost(step.ids, step.lengths, step.running_ids, step.used, step.contexts, cache)
            if not i:
                first = ms
            elapsed += ms * self.scales[step.decode]
        # Charge only work still outstanding after the explicit forecast.
        last = steps[-1]
        elapsed += (last.pending + last.backlog) * (self.prompt_ms / max(1, self.prompt_rows))
        if extra and last.ready:
            mid = (extra + 1) // 2
            end = dict(zip(last.ids, last.contexts))
            contexts = tuple(end.get(i, 0) + mid for i in last.ready_ids)
            running = tuple(i for i in last.running_ids if i not in last.finished)
            pages = min(self.full, last.logical + (last.ready * mid + PAGE - 1) // PAGE)
            ms = self._cost(last.ready_ids, (1,) * last.ready, running, pages, contexts, cache)
            elapsed += extra * (ms * self.scales[1])
        return (sum(s.emitted for s in steps) + extra * last.ready) / elapsed, first

    def plan(self, queue, pool, ids):
        """Return a one-step page limit. Do not inspect future arrivals or token values."""
        if self.pending is not None:
            raise RuntimeError("Previous calibration has not been joined")
        self.nominal = None
        available = self.base + 3 * pool.borrowed // 2
        logical = queue.logical
        if not pool.used or available >= self.full or logical > available:
            return self.full
        if not queue.may_admit:
            growth = sum(q.ready and q.computed % PAGE == 0 for q in queue.running)
            if logical + growth <= available:
                return self.full

        view = (self.frames[-1], self.frames[-2], tuple(ids), tuple(pool.slots))
        required = queue.forced(available, self.full)
        if required is not None:
            self.forced += 1
            self.pending = self.worker.submit(self._single, view, required)
            return required.logical

        probe = queue.forecast(self.full, 1, self.full)
        if not probe or probe[0].used <= available:
            return self.full
        proposed = probe[0]
        horizon = max(2, min(10, 1 + ceil(proposed.admission_pages * PAGE / (ROWS - BATCH))))
        keep = queue.forecast(available, horizon, self.full)
        lend = queue.forecast(proposed.logical, horizon, self.full)
        if not lend or lend[0] != proposed:
            raise RuntimeError("Inconsistent KV admission forecast")

        # Extend both sides to the same estimated release, bounded by the
        # tighter remaining physical capacity. These pages are never allocated.
        width = max(len(queue.running), len(proposed.running_ids))
        distance = ceil(self.outputs / ((self.ends + 1) * width))
        free = self.full - max(seq[-1].logical for seq in (keep, lend) if seq)
        extra = min(max(0, distance - horizon), PAGE * free // width)
        if any(s.finished for seq in (keep, lend) for s in seq):
            extra = 0

        _bind(self.predictor, *view, pool.history)
        task = self.worker.submit(self._score, keep, extra)
        try:
            new_rate, new_time = self._score(lend, extra)
        finally:
            old_rate, old_time = task.result()
        self.compared += 1
        # Progress, active writes and recovery take precedence over the quote.
        if (len(keep) < len(lend) or len(keep[0].victims) > len(proposed.victims)
                or proposed.repair or new_rate >= old_rate):
            self.nominal = new_time
            return proposed.logical
        self.deferred += 1
        self.nominal = old_time
        return available

    def observe(self, step, elapsed_ms, ended, gains):
        self.outputs += step.emitted
        self.ends += ended
        self.predictor.gains = gains
        if not step.decode:
            self.prompt_ms += elapsed_ms
            self.prompt_rows += step.rows
        if self.nominal is not None:
            index = step.decode
            ratio = elapsed_ms / self.nominal
            if isfinite(ratio) and ratio > 0:
                self.samples[index] += 1
                self.scales[index] += (ratio - self.scales[index]) / min(32, self.samples[index])
