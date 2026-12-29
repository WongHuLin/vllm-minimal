# SPDX-License-Identifier: Apache-2.0
"""Greedy verification inside the target pages already granted by the FIFO."""
from .scheduler import PAGE, ROWS

DEPTH = 4


def limits(step, lengths):
    """Per-request draft caps after accounting for the real input and its output."""
    if not step.decode:
        return (0,) * step.batch
    spare = ROWS - step.rows
    caps = []
    for rid, ctx in zip(step.ids, step.contexts, strict=True):
        k = max(0, min(DEPTH, (-ctx) % PAGE, lengths[rid] - ctx - 1, spare))
        caps.append(k)
        spare -= k
    return tuple(caps)


def verified(drafts, predictions, stop):
    """Consume all target rows, emitting the matching prefix and correction or bonus."""
    if len(predictions) != len(drafts) + sum(map(len, drafts)):
        raise ValueError("Expected one target prediction per verification row")
    outputs = []
    offset = 0
    for draft in drafts:
        if len(draft) > DEPTH:
            raise ValueError("Draft exceeds supported depth")
        row = []
        for j in range(len(draft) + 1):
            token = predictions[offset + j]
            row.append(token)
            if token in stop or j == len(draft) or token != draft[j]:
                break
        outputs.append(row)
        offset += len(draft) + 1
    return outputs


def advance(live, step, outputs, stop):
    """Commit once after Scheduler.advance. The caller appends tokens and releases ended IDs."""
    if not step.decode:
        raise ValueError("Only pure decode steps can commit drafts")
    ended = set(step.finished)
    running = {q.id: q for q in live.running}
    updates = []
    for rid, ctx, row in zip(step.ids, step.contexts, outputs, strict=True):
        extra = len(row) - 1
        if not 0 <= extra <= min(DEPTH, (-ctx) % PAGE) or any(t in stop for t in row[:-1]):
            raise ValueError("Invalid in-page verification prefix")
        if rid in step.finished:
            if extra:
                raise ValueError("Length-completed request cannot accept drafts")
            continue
        q = running.get(rid)
        if q is None or not q.ready or q.computed != ctx:
            raise ValueError("Stale decode step")
        if ctx + len(row) > q.limit:
            raise ValueError("Verified output exceeds request limit")
        if row[-1] in stop or ctx + len(row) == q.limit:
            ended.add(rid)
        updates.append((q, extra))
    # Scheduler.advance already counted one input. The last emitted token
    # remains pending and all rejected KV rows stay beyond the new frontier.
    for q, extra in updates:
        q.target += extra
        q.computed += extra
    live.finish(ended)
    return ended
