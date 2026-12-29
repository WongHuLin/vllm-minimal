# SPDX-License-Identifier: Apache-2.0
"""A10 test. Check committed FP16 rows across page boundaries, replay and EOS."""
import hashlib
import os
from unittest.mock import patch

from vmini import LLM
from vmini.scheduler import PAGE, Scheduler


class CheckedLLM(LLM):
    def _step(self, chunks, offsets, lengths, *args, **kwargs):
        logits = super()._step(chunks, offsets, lengths, *args, **kwargs)
        step = self.step
        assert self.pool.used == step.used
        verify = kwargs.get("wide", False)
        rows = iter(logits.cpu().numpy())
        for rid, ctx, end, chunk, emit in zip(step.ids, step.contexts, lengths, chunks, step.sample, strict=True):
            assert (ctx - 1) // PAGE == (end - 1) // PAGE
            assert 0 <= end - ctx <= 4 and (verify or ctx == end)
            # Derive the committed prefix independently, before the actual sampler.
            guesses = chunk[1:] if verify else []
            for guess in [*guesses, None]:
                row = next(rows)
                if emit:
                    self.observed[rid].append(hashlib.sha256(row).digest())
                    token = int(row.argmax())
                    emit = token == guess and token not in self.stop
        assert next(rows, None) is None
        return logits


def check():
    model = CheckedLLM(os.environ["MODEL"], gpu_expert_slots=64, min_avg_slots=63,
                       eagle3=os.environ["EAGLE"])
    head = model.eagle3
    advance = Scheduler.advance

    def record(queue, *args, **kwargs):
        model.step = advance(queue, *args, **kwargs)
        return model.step

    def prompts(lengths):
        return [[785, 6722, 1000 + i] + [315] * (n - 3) for i, n in enumerate(lengths)]

    def compare(prompts, count, limit, policy="physical"):
        for draft in (None, head):
            model.eagle3 = draft
            model.observed = [[] for _ in prompts]
            output = model.generate_online(prompts, max_tokens=count, max_length=limit, policy=policy)
            assert list(map(len, output)) == list(map(len, model.observed))
            assert not model.pool.used and model.pool.slots == [64] * 48
            if draft is None:
                expected = output, model.observed
            else:
                assert (output, model.observed) == expected
        stats = model.online_stats
        assert stats["verify_steps"] and stats["proposed"]
        print("PASS", policy, len(output), "requests,", sum(map(len, output)), "logit rows,", stats)
        return output

    model.stop = set()
    with patch.object(Scheduler, "advance", record):
        # 72 usable pages. All 32 requests need to grow after their first draft.
        batch = prompts([14] * 16 + [30] * 16)
        compare(batch, 12, 48)
        assert model.online_stats["preemptions"] and model.online_stats["recomputed_tokens"]
        if model.cpu_team:
            compare(batch, 12, 48, "compute")
        # Chunked prefill and rolling draft history, then all five legal query widths.
        compare(prompts([1025, 15]), 34, 1100)
        batch = prompts(range(11, 17))
        # Use a chat prompt for the EOS check. Repeated padding can lead to
        # a constant continuation with no distinct token after prefill.
        batch[1] = [151644, 872, 198, 17, 10, 17, 30, 151645, 198, 151644, 77091, 198]
        outputs = compare(batch, 12, 64)
        assert outputs[1][0] != outputs[1][1]
        model.stop = {outputs[1][1]}
        stopped = compare(batch, 12, 64)
        assert stopped[1] == outputs[1][:2]


if __name__ == "__main__":
    check()
