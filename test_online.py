# SPDX-License-Identifier: Apache-2.0
"""A10 parity across different admission, preemption and replay schedules."""
import gc
import hashlib
import os
from unittest.mock import patch

import torch

from vmini import LLM
from vmini.scheduler import Scheduler


class CheckedLLM(LLM):
    def _step(self, *args):
        logits = super()._step(*args)
        rows = [hashlib.sha256(row).digest() for row in logits.cpu().numpy()]
        if self.step is None:
            self.reference.append(rows)
        else:
            for rid, emit, digest in zip(self.step.ids, self.step.sample, rows, strict=True):
                if emit:
                    self.observed[rid].append(digest)
        return logits


def check():
    # The first 32 requests grow from 40 to 72 pages. Eight finish early,
    # making room for four new prompts. The next page boundary forces replay.
    lengths = [16] * 24 + [32] * 8 + [8] * 4
    prompts = [[785, 6722, 1000 + i] + [315] * (n - 3) for i, n in enumerate(lengths)]
    path = os.environ["MODEL"]
    model = CheckedLLM(path, kv_base_pages=160, min_avg_slots=128, cpu_first=None)
    model.step, model.reference = None, []
    full = model.generate(prompts, 22)
    expected = [out[:37-n] for out, n in zip(full, lengths)]
    digests = [[] for _ in prompts]
    for t, rows in enumerate(model.reference):
        active = (i for i, out in enumerate(full) if len(out) > t)
        for i, digest in zip(active, rows, strict=True):
            if t < len(expected[i]):
                digests[i].append(digest)
    assert model.moe_stats["misses"] == 0
    del model
    gc.collect()
    torch.cuda.empty_cache()

    affinity = os.sched_getaffinity(0)
    model = CheckedLLM(path, gpu_expert_slots=64, min_avg_slots=63)
    assert model.cpu_team, "This test needs 32 physical CPU cores with AVX-512 FP16"
    advance = Scheduler.advance

    def record(queue, *args, **kwargs):
        # The live step always follows any speculative length-only trials.
        model.step = advance(queue, *args, **kwargs)
        return model.step

    with patch.object(Scheduler, "advance", record):
        for policy in ("physical", "compute"):
            model.observed = [[] for _ in prompts]
            output = model.generate_online(prompts, max_tokens=22, max_length=37, policy=policy)
            assert output == expected and model.observed == digests
            assert os.sched_getaffinity(0) == affinity
            assert model.pool.used == 0 and model.pool.slots == [64] * 48
            stats = model.online_stats
            assert model.moe_stats["cpu_routes"] > 0
            if policy == "physical":
                assert stats["preemptions"] and stats["recomputed_tokens"]
            else:
                assert stats["forced"] and stats["compared"]
            print(policy, "PASS", len(output), "requests,", sum(map(len, output)), "logit rows,",
                  model.pool.peak_pages, "peak pages,", stats, model.moe_stats, flush=True)


if __name__ == "__main__":
    check()
