# SPDX-License-Identifier: Apache-2.0
"""Incremental greedy generation. Only submitted requests are visible to the planner."""
from itertools import pairwise
from math import isfinite
from time import perf_counter, sleep

from .scheduler import PAGE, Scheduler


def _release(pool, ids, dead):
    if dead:
        keep = [j for j, rid in enumerate(ids) if rid not in dead]
        pool.release(keep)
        ids[:] = [ids[j] for j in keep]


def run(model, prompts, arrivals, max_tokens, limit, policy):
    pool = model.pool
    times = [0.] * len(prompts) if arrivals is None else list(arrivals)
    if len(times) != len(prompts) or any(not isfinite(t) or t < 0 for t in times):
        raise ValueError("Provide one finite nonnegative arrival in seconds per request")
    if any(a > b for a, b in pairwise(times)):
        raise ValueError("Arrivals must be in FIFO order")
    if type(limit) is not int or not 1 < limit <= model.context:
        raise ValueError("Invalid context limit")
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
        raise ValueError("max_tokens must be positive or None")
    if not prompts or any(not x or len(x) >= limit or len(x) > PAGE * pool.capacity for x in prompts):
        raise ValueError("Every prompt must fit in KV and allow at least one output")
    if any(type(t) is not int or not 0 <= t < 151936 for row in prompts for t in row):
        raise ValueError("Invalid token ID")

    tokens = [list(row) for row in prompts]
    sizes = list(map(len, tokens))
    live, ids = Scheduler(), []
    stats = {"preemptions": 0, "recomputed_tokens": 0}
    model._counts.zero_()
    pool.begin(0)
    try:
        next_id, start = 0, perf_counter()
        while next_id < len(tokens) or live.running or live.waiting:
            if not live.running and not live.waiting:
                delay = start + times[next_id] - perf_counter()
                if delay > 0:
                    sleep(delay)
            now = perf_counter()
            while next_id < len(tokens) and times[next_id] <= now - start:
                n = sizes[next_id]
                live.add(next_id, n, limit if max_tokens is None else min(n + max_tokens, limit))
                next_id += 1
            if not live.running and not live.waiting:
                continue

            cap = pool.capacity if policy is None else policy.plan(live, pool, ids)
            begin = perf_counter()
            step = live.advance(cap)
            if step is None:
                raise ValueError("KV capacity exhausted for a single active request")
            stats["preemptions"] += len(step.victims)
            stats["recomputed_tokens"] += step.recomputed
            _release(pool, ids, step.victims)
            # Admission reserves logical pages. Materialize rows only on first use.
            fresh = [i for i in step.ids if i not in ids]
            if fresh:
                pool.admit(len(fresh))
                ids.extend(fresh)
            order = None if tuple(ids) == step.ids else [ids.index(i) for i in step.ids]
            offsets = [end - n for end, n in zip(step.contexts, step.lengths)]
            chunks = [tokens[i][a:b] for i, a, b in zip(step.ids, offsets, step.contexts)]
            logits = model._step(chunks, offsets, step.contexts, model.cpu_team is not None, order)
            if policy is not None:
                tick = perf_counter()
                policy.stage(pool, ids, step.decode)
                begin += perf_counter() - tick
            sampled = logits.argmax(-1).tolist()
            if policy is not None:
                tick = perf_counter()
                policy.join()
                begin += perf_counter() - tick

            ended = set(step.finished)
            for i, token, emit in zip(step.ids, sampled, step.sample, strict=True):
                if emit:
                    tokens[i].append(token)
                    if token in model.stop:
                        ended.add(i)
            live.finish(ended)
            _release(pool, ids, ended)
            if policy is not None:
                gains = model._feedback()
                policy.observe(step, (perf_counter() - begin) * 1000, len(ended), gains)
    finally:
        pool.release([])
    if policy is not None:
        stats.update(forced=policy.forced, compared=policy.compared, deferred=policy.deferred)
    model.online_stats = stats
    return [row[n:] for row, n in zip(tokens, sizes)]
