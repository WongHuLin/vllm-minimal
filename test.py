"""Run with MODEL=/path/to/Qwen3-30B-A3B-GPTQ-Int4 python test.py."""
import os
import unittest

import torch

from vmini import LLM

# Fixed prompts and greedy tokens from the FP16 invariant reference.
FRANCE = [785, 6722, 315, 9625, 374]
MATH = [14880, 100768, 220, 16, 22, 488, 220, 17, 20, 1773]
CODE = [750, 75698, 1445, 982, 257]


class TestGreedy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = LLM(os.environ["MODEL"])

    @classmethod
    def tearDownClass(cls):
        del cls.model
        torch.cuda.empty_cache()

    def test_golden(self):
        actual = self.model.generate([FRANCE, MATH, CODE], 12)
        self.assertEqual(actual, [
            [12095, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315],
            [220, 16, 22, 488, 220, 17, 20, 284, 220, 19, 17, 271],
            [421, 308, 2651, 220, 16, 510, 260, 470, 308, 198, 257, 770],
        ])

    def test_batch_and_order(self):
        # Cross the 16-token KV page and 64-row attention tile boundaries.
        prompts = [FRANCE, MATH * 2, CODE * 13]
        expected = [self.model.generate([q], 16)[0] for q in prompts]
        self.assertEqual(self.model.generate(prompts[::-1], 16), expected[::-1])
        self.assertEqual(self.model.generate(prompts, 16), expected)

    @torch.inference_mode()
    def test_bitwise_logits(self):
        def run(rows):
            pages = torch.arange(4 * rows, device="cuda", dtype=torch.int32).view(rows, 4)
            cache = self.model.embedding.new_empty((48, 2, 4 * rows, 16, 4, 128))
            return pages, cache

        prompt = CODE * 4
        full = self.model._step([prompt], [0], *run(1))
        pages, cache = run(2)
        self.model._step([FRANCE, prompt[:-1]], [0, 0], pages, cache)
        split = self.model._step([[13], prompt[-1:]], [len(FRANCE), len(prompt)-1], pages, cache)
        self.assertTrue(torch.equal(full[0].view(torch.int16), split[1].view(torch.int16)))

    @torch.inference_mode()
    def test_expert_cache(self):
        # Force all 128 experts, then change the working set and reuse the cache.
        layer = self.model.layers[0]
        w13, s13 = layer.w13
        w2, s2 = layer.w2
        host = [t.cpu().pin_memory() for t in (w13, w2)]
        moe = torch.ops.vmini.moe
        torch.manual_seed(42)
        for slots in (1, 7, 32, 96, 127):
            a, b = w13[:slots].clone(), w2[:slots].clone()
            state = torch.zeros(2, slots, dtype=torch.int32, device="cuda")
            state[0] = torch.arange(slots, device="cuda")
            for m in (32, 1, 9, 257, 2):
                x = torch.randn(m, 2048, device="cuda", dtype=torch.float16)
                gate = torch.randn(m, 128, device="cuda", dtype=torch.float16)
                if m == 32:
                    gate.view(-1, 16, 16, 8).diagonal(dim1=1, dim2=2).add_(20)
                ref = moe(x, gate, w13, s13, w2, s2)
                y = moe(x, gate, a, s13, b, s2, *host, state)
                self.assertTrue(torch.equal(ref.view(torch.int16), y.view(torch.int16)), (slots, m))
                ids = state[0].long()
                self.assertEqual(ids.unique().numel(), slots)
                self.assertTrue(torch.equal(a, w13[ids]) and torch.equal(b, w2[ids]))

    def test_invalid_input(self):
        for slots in (0, 129, True, 2.5):
            with self.assertRaises(ValueError):
                LLM(os.environ["MODEL"], gpu_expert_slots=slots)
        for prompts in ([], [[]], [[-1]], [[151936]]):
            with self.assertRaises(ValueError):
                self.model.generate(prompts)


class TestPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = LLM(os.environ["MODEL"], kv_base_pages=1)

    @torch.inference_mode()
    def test_round_robin_lru_and_reuse(self):
        p = self.model.pool
        gate = torch.eye(16, dtype=torch.float16, device="cuda").repeat_interleave(8, 1)
        x = torch.randn(16, 2048, dtype=torch.float16, device="cuda")
        def run(i):
            l = p.layers[i]
            return torch.ops.vmini.moe(x, gate.clone(), *l.w13, *l.w2, *l.cache)

        # Activate every expert to fill any empty slots from previous tests.
        for i in range(48):
            run(i)
        ref = run(1)
        p.state[0, 1, 4] = 20
        p.state[32, 1, 3] = 100  # older, but not its turn
        p.state[1, 1, 6] = 30
        old = p.units.clone()
        p.begin(3)
        try:
            p.reserve([1, 1, 1])  # one base page, two borrowed slots
            self.assertEqual(p.slots, [127] * 2 + [128] * 46)
            self.assertEqual(p.pairs[1:].flatten().tolist(), [*old[0, 4].tolist(), old[1, 6, 0].item()])
            self.assertEqual(len(p.free), 2)
            p.reserve([17, 1, 1])
            self.assertEqual((p.borrowed, len(p.free)), (2, 0))
            p.reserve([33, 1, 1])
            self.assertEqual(p.slots, [127] * 3 + [128] * 45)
            live = p.pairs.flatten().long()
            p.storage[live] = 37
            self.assertTrue(torch.equal(ref.view(torch.int16), run(1).view(torch.int16)))
            self.assertTrue((p.storage[live] == 37).all())
            keep = p.pairs[1:3].clone()
            p.release([1, 2])
            self.assertTrue(torch.equal(p.pairs, keep))
            self.assertEqual(p.slots, [127] + [128] * 47)
            self.assertEqual(p.state[1, 0, 127].item(), -1)
            self.assertTrue(torch.equal(ref.view(torch.int16), run(1).view(torch.int16)))
            self.assertTrue((p.storage[keep.flatten().long()] == 37).all())
            all_units = torch.cat((p.units[p.state[:, 0] != -2].flatten(), keep.flatten(), p.free))
            self.assertEqual(all_units.unique().numel(), len(p.storage))
            self.assertEqual(all_units.numel(), len(p.storage))
        finally:
            p.release([])

    @torch.inference_mode()
    def test_round_boundary(self):
        p = self.model.pool
        p.begin(2)
        try:
            p.reserve([48 * 16, 24 * 16])  # 71 pages above base, 48 slots
            self.assertEqual(p.slots, [127] * 48)
            p.reserve([48 * 16, 26 * 16])  # start a second round
            self.assertEqual(p.slots, [126] + [127] * 47)
            p.release([0])  # reverse across the round boundary
            self.assertEqual(p.slots, [127] * 32 + [128] * 16)
            p.reserve([49 * 16])
            self.assertEqual(p.slots, [127] * 32 + [128] * 16)
            p.reserve([50 * 16])
            self.assertEqual(p.slots, [127] * 33 + [128] * 15)
        finally:
            p.release([])

    @torch.inference_mode()
    def test_capacity_and_failure(self):
        p = self.model.pool
        p.begin(1)
        try:
            p.reserve([16 * p.capacity])
            self.assertEqual(p.slots, [1] * 48)
            with self.assertRaises(ValueError):
                p.reserve([16 * p.capacity + 1])
            with self.assertRaises(ValueError):
                p.reserve([16])
            with self.assertRaises(ValueError):
                p.release([0, 0])
            self.assertEqual(p.used, p.capacity)
        finally:
            p.release([])
        self.assertEqual(p.slots, [128] * 48)

    def test_early_stop_and_reuse(self):
        m = self.model
        long = FRANCE * 240
        stop = m.generate([long], 1)[0][0]
        original = m.stop
        try:
            m.stop = {stop}
            other = MATH if stop != 220 else CODE
            expected = m.generate([other], 12)[0]
            self.assertGreater(len(expected), 1)
            self.assertEqual(m.generate([long, other], 12), [[stop], expected])
            self.assertEqual((m.pool.peak_pages, m.pool.used, m.pool.slots), (76, 0, [128] * 48))
            self.assertEqual(m.generate([other], 12), [expected])
        finally:
            m.stop = original


if __name__ == "__main__":
    unittest.main(verbosity=2)
