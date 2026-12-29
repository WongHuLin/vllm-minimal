# SPDX-License-Identifier: Apache-2.0
"""Length-only FIFO shared by actual steps and counterfactuals.

The pool owns all physical pages. A running request reserves the whole
prompt or replay target even while only part of it has been computed.
"""
from collections import deque
from dataclasses import dataclass, replace

PAGE = 16
BATCH = 32
ROWS = 1024


@dataclass(slots=True)
class Seq:
    id: int
    target: int
    limit: int
    computed: int = 0
    lost: int = 0

    @property
    def pages(self):
        return (self.target + PAGE - 1) // PAGE

    @property
    def ready(self):
        return self.computed == self.target


@dataclass(frozen=True, slots=True)
class Step:
    ids: tuple[int, ...]
    lengths: tuple[int, ...]
    contexts: tuple[int, ...]
    sample: tuple[bool, ...]
    running_ids: tuple[int, ...]
    ready_ids: tuple[int, ...]
    finished: tuple[int, ...]
    admitted: tuple[int, ...]
    victims: tuple[int, ...]
    decode: bool
    logical: int
    used: int
    admission_pages: int
    repair: bool
    pending: int
    backlog: int
    recomputed: int

    @property
    def batch(self):
        return len(self.ids)

    @property
    def ready(self):
        return len(self.ready_ids)

    @property
    def emitted(self):
        return sum(self.sample)

    @property
    def rows(self):
        return sum(self.lengths)


class Scheduler:
    def __init__(self):
        self.running: list[Seq] = []
        self.waiting: deque[Seq] = deque()
        self._defer = False

    def add(self, rid: int, prompt_length: int, max_length: int):
        if not 0 < prompt_length < max_length:
            raise ValueError("Request needs a prompt and room for an output")
        self.waiting.append(Seq(rid, prompt_length, max_length))

    @property
    def logical(self):
        return sum(q.pages for q in self.running)

    @property
    def may_admit(self):
        return bool(self.waiting) and len(self.running) < BATCH and not self._defer

    def finish(self, ids):
        """Release EOS completions. Length completions were removed in advance."""
        if ids:
            done = set(ids)
            keep = [q for q in self.running if q.id not in done]
            if len(keep) < len(self.running):
                self.running = keep
                self._defer = False

    def _decode(self, used, victims=()):
        active = tuple(q.id for q in self.running)
        contexts = tuple(q.computed + 1 for q in self.running)
        finished = tuple(q.id for q in self.running if q.computed + 2 >= q.limit)
        ready = tuple(i for i in active if i not in finished) if finished else active
        return Step(active, (1,) * len(active), contexts, (True,) * len(active),
                    active, ready, finished, (), victims, True, used, used,
                    0, False, 0, sum(q.lost for q in self.waiting), 0)

    def forced(self, cap0: int, full: int) -> Step | None:
        """Without these writes the FIFO must preempt or stall. No state changes."""
        if not self.running or not all(q.ready for q in self.running):
            return None
        held = self.logical
        if self.may_admit and held + self.waiting[0].pages <= full:
            return None
        need = held + sum(q.computed % PAGE == 0 for q in self.running)
        if held <= cap0 < need <= full:
            return self._decode(need)
        return None

    def advance(self, cap: int, hold=False) -> Step | None:
        """Plan and apply one step, assuming no unknown EOS. None means no progress."""
        logical = self.logical
        if cap < logical:
            return None
        admitted = []
        repair = False
        hold = hold and bool(self.running)
        while self.may_admit:
            q = self.waiting[0]
            if (hold and not q.lost) or logical + q.pages > cap:
                break
            self.running.append(self.waiting.popleft())
            logical += q.pages
            admitted.append(q.id)
            repair |= bool(q.lost)

        if not self.running:
            return None
        if any(not q.ready for q in self.running):
            return self._mixed(cap, logical, tuple(admitted), repair)

        # Keep the longest prefix that can grow, without evicting the last row.
        if self.running[0].computed // PAGE + 1 > cap:
            return None
        growth = sum(q.computed % PAGE == 0 for q in self.running)
        victims = []
        while logical + growth > cap:
            q = self.running.pop()
            logical -= q.pages
            growth -= q.computed % PAGE == 0
            q.lost, q.computed = q.computed, 0
            self.waiting.appendleft(q)
            victims.append(q.id)
            self._defer = True
        step = self._decode(logical + growth, tuple(victims))
        for q in self.running:
            q.computed += 1
            q.target += 1
        self.finish(step.finished)
        return step

    def _mixed(self, cap, logical, admitted, repair):
        active = tuple(q.id for q in self.running)
        added = sum(q.pages for q in self.running if q.id in admitted)
        ids, lengths, contexts, sample, finished = [], [], [], [], []
        budget = ROWS
        recomputed = 0
        # Decode first. Skip blocked writes until the prefill chunks complete.
        for q in sorted(self.running, key=lambda q: not q.ready):
            if not budget:
                break
            if q.ready:
                needs_page = q.computed % PAGE == 0
                if needs_page and logical == cap:
                    continue
                logical += needs_page
                q.target += 1
            count = min(budget, q.target - q.computed)
            budget -= count
            ids.append(q.id)
            lengths.append(count)
            q.computed += count
            contexts.append(q.computed)
            # A restored prefix already produced its next token.
            sample.append(q.ready and not q.lost)
            if q.lost:
                recomputed += count
                if q.ready:
                    q.lost = 0
            if sample[-1] and q.computed + 1 >= q.limit:
                finished.append(q.id)
        used = sum((q.computed + PAGE - 1) // PAGE for q in self.running)
        self.finish(finished)
        ready = tuple(q.id for q in self.running if q.ready)
        pending = sum(q.target - q.computed for q in self.running if not q.lost)
        backlog = sum(q.lost for q in self.waiting)
        backlog += sum(q.lost - q.computed for q in self.running if q.lost)
        return Step(tuple(ids), tuple(lengths), tuple(contexts), tuple(sample), active,
                    ready, tuple(finished), admitted, (), False, logical, used,
                    added, repair, pending, backlog, recomputed)

    def forecast(self, cap: int, steps: int, full: int) -> list[Step]:
        """Try a first-step lease. Allow repairs while waiting for a release."""
        sim = Scheduler()
        sim.running = [replace(q) for q in self.running]
        sim.waiting = deque(replace(q) for q in self.waiting)
        sim._defer = self._defer
        result = []
        released = False
        for i in range(steps):
            step = sim.advance(cap if i == 0 else full, hold=i > 0 and not released)
            if step is None:
                break
            released |= bool(step.finished)
            result.append(step)
        return result
