"""A10 end-to-end parity of resident, GPU-only miss handling and automatic CPU dispatch."""
import gc
import hashlib
import os
import unittest

import torch

from vmini import LLM


class CheckedLLM(LLM):
    def _step(self, *args):
        logits = super()._step(*args)
        self.digests.append(hashlib.sha256(logits.cpu().numpy().tobytes()).digest())
        return logits


class TestHybrid(unittest.TestCase):
    def test_generation(self):
        path = os.environ["MODEL"]
        prompts = [[785, 6722, 315, 1000 + i, 374] for i in range(32)]
        before = os.sched_getaffinity(0)
        expected = None
        for slots, cpu in [(128, None), (64, None), (64, "auto")]:
            model = CheckedLLM(path, gpu_expert_slots=slots,
                               kv_base_pages=64 if slots == 128 else 1, cpu_first=cpu)
            model.digests = []
            result = model.generate(prompts, 16)
            if expected is None:
                expected = result, model.digests
            self.assertEqual((result, model.digests), expected)
            self.assertEqual(os.sched_getaffinity(0), before)
            self.assertEqual(model.pool.used, 0)
            self.assertEqual(model.pool.slots, [slots] * 48)
            stats = model.moe_stats
            print(slots, model.cpu_team, stats, flush=True)
            self.assertEqual(stats["activations"], stats["misses"] + stats["hits"])
            self.assertEqual(stats["misses"], stats["dma_refills"] + stats["read_only"] + stats["cpu_experts"])
            self.assertLessEqual(stats["cpu_refills"], stats["cpu_experts"])
            self.assertEqual(stats["read_only"], stats["read_only_single_tile"] + stats["read_only_multi_tile"])
            if slots == 128:
                self.assertEqual(stats["misses"], 0)
            else:
                self.assertGreater(stats["dma_refills"], 0)
                self.assertGreater(stats["read_only"], 0)
            if model.cpu_team:
                self.assertGreater(stats["cpu_experts"], 0)
                self.assertGreaterEqual(stats["cpu_routes"], stats["cpu_experts"])
                self.assertLessEqual(stats["cpu_peak_routes"], 8 * len(prompts))
                # A rejected allocation must leave both the pool and caller usable.
                capacity = model.pool.capacity
                try:
                    model.pool.capacity = 1
                    with self.assertRaisesRegex(ValueError, "KV requires"):
                        model.generate(prompts, 1)
                finally:
                    model.pool.capacity = capacity
                self.assertEqual(os.sched_getaffinity(0), before)
                self.assertFalse(model.pool.rows)
                model.digests = []
                self.assertEqual(model.generate(prompts, 16), result)
                self.assertEqual(model.digests, expected[1])
            else:
                self.assertEqual(stats["cpu_routes"], 0)
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main(verbosity=2)
