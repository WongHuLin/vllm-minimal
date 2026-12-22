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
    def test_physical_round_trip(self):
        p = self.model.pool
        layer = self.model.layers[0]
        up, down = p.weights(0)
        scales = [bank[1].clone() for bank in (layer.w13, layer.w2)]
        p.begin(2)
        try:
            p.reserve([72 * 16, 16])
            self.assertEqual((p.used, p.slots), (73, 127))
            loan = int(p.physical[0, 127])
            self.assertEqual(p.storage[0, int(p.page_map[0, 1])].data_ptr(), up[loan].data_ptr())
            self.assertEqual(p.storage[0, int(p.page_map[0, 49])].data_ptr(), down[loan].data_ptr())
            layers = torch.arange(48, device="cuda")
            p.storage[layers, p.page_map[:, p.rows[1][0]].long()] = 37
            p.reserve([73 * 16, 16])
            self.assertTrue(all(l.cache[3].numel() == 126 for l in p.layers))
            with self.assertRaises(ValueError):
                p.reserve([p.capacity * 16, 16])
            with self.assertRaises(ValueError):
                p.reserve([16, 16])
            with self.assertRaises(ValueError):
                p.release([1, 1])
            self.assertEqual((p.used, p.slots), (74, 126))
            p.release([1])
            self.assertEqual((p.used, p.slots), (1, 128))
            self.assertTrue((p.storage[layers, p.page_map[:, p.rows[0][0]].long()] == 37).all())
            self.assertTrue((p.state[:, 0, -2:] == -1).all())
            for bank, scale in zip((layer.w13, layer.w2), scales):
                self.assertTrue(scale.is_cuda and torch.equal(scale.view(torch.int16), bank[1].view(torch.int16)))
        finally:
            p.release([])

    @torch.inference_mode()
    def test_lru_shrink(self):
        p = self.model.pool
        # Fill any empty slots left by a prior batch, then make a different
        # prefix slot oldest in each layer. Give the two tail slots recent use.
        gate = torch.eye(16, dtype=torch.float16, device="cuda").repeat_interleave(8, 1)
        x = torch.zeros(16, 2048, dtype=torch.float16, device="cuda")
        for i, layer in enumerate(p.layers):
            torch.ops.vmini.moe(x, gate.clone(), *layer.w13, *layer.w2, *layer.cache)
            p.state[i, 1, i] = 20
            p.state[i, 1, 64] = 10
            p.state[i, 0, 65] = -1
        before = p.state.cpu()
        physical = p.physical.cpu()
        p.begin(2)
        try:
            p.reserve([16, 16])  # first use the empty slot
            p.reserve([16 * 145, 16])  # two more slots in one operation
            self.assertEqual(p.slots, 125)
            after = p.state.cpu()
            current = p.physical.cpu()
            page_map = p.page_map[:, 1:217].cpu()
            for i, layer in enumerate(p.layers):
                expected = set(before[i, 0].tolist()) - {-1, int(before[i, 0, i]), int(before[i, 0, 64])}
                self.assertEqual(set(after[i, 0].tolist()), expected)
                # Each donor gives exactly its own 48 W13 + 24 W2 pages.
                donors = physical[i, [65, i, 64]]
                self.assertTrue(torch.equal(current[i, 125:].flip(0), donors))
                self.assertTrue(torch.equal(page_map[i], p.slot_pages[donors.long()].flatten().cpu()))
                old = dict(zip(before[i, 0].tolist(), physical[i].tolist()))
                self.assertEqual(current[i, :125].tolist(), [old[e] for e in after[i, 0].tolist()])
                for j in (i, 64, 65):
                    owner = int(after[i, 0, j])
                    for bank, cpu in zip((layer.w13, layer.w2), layer.cache[:2]):
                        self.assertTrue(torch.equal(bank[0][old[owner]].cpu(), cpu[owner]))
            # Force misses and multiple waves. No fill may write a borrowed byte.
            layers = torch.arange(48, device="cuda")[:, None]
            pages = p.page_map[:, 1:217].long()
            p.storage[layers, pages] = 37
            for layer in p.layers:
                torch.ops.vmini.moe(x, gate.clone(), *layer.w13, *layer.w2, *layer.cache)
            self.assertTrue((p.storage[layers, pages] == 37).all())
            after = p.state.cpu()
            p.release([1])
            self.assertEqual(p.slots, 128)
            self.assertTrue((p.state[:, 0, 125:] == -1).all())
            p.reserve([32])
            self.assertTrue(torch.equal(p.state[:, :, :125].cpu(), after))
        finally:
            p.release([])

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
            self.assertEqual((m.pool.peak_pages, m.pool.used, m.pool.slots), (76, 0, 128))
            self.assertEqual(m.generate([other], 12), [expected])
        finally:
            m.stop = original


if __name__ == "__main__":
    unittest.main(verbosity=2)
