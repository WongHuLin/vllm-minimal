"""Run with MODEL=/path/to/Qwen3-30B-A3B-GPTQ-Int4 python test.py."""
import os
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from vmini import LLM
from vmini.pool import Pool

# Fixed prompts and greedy tokens from the FP16 invariant reference.
FRANCE = [785, 6722, 315, 9625, 374]
MATH = [14880, 100768, 220, 16, 22, 488, 220, 17, 20, 1773]
CODE = [750, 75698, 1445, 982, 257]


class TestPhysicalCapacity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.ops.load_library(str(Path(__file__).resolve().parent / "vmini/ops.so"))

    def test_limits(self):
        for slots in (0, 1.5, True, 129):
            with self.assertRaises(ValueError):
                Pool(slots, 1)
        with self.assertRaises(ValueError):
            Pool(1, 0)
        self.assertEqual(Pool(1, 1).capacity, 1)
        self.assertEqual(Pool(3, 1, min_avg_slots=2).capacity, 73)

    @torch.inference_mode()
    def test_last_loan_and_reuse(self):
        p = Pool(3, 1)  # Non-aligned pitch, capacity of 145 pages.
        p.begin(2)
        p.reserve([16, 16])
        self.assertEqual(p.slots, [2] + [3] * 47)
        # Force a failure after donors are published but before KV writes.
        before = vars(p).copy()
        with patch("vmini.pool.torch.nn.functional.pad", side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                p.reserve([16 * 144, 16])
        for key, value in before.items():
            self.assertIs(getattr(p, key), value)
        original = p.page_ids[:, 1].clone()
        for _ in range(2):
            p.reserve([16 * 144, 16])
            self.assertEqual(p.slots, [1] * 48)
            self.assertEqual((p.used, p.borrowed), (145, 96))
            self.assertTrue(torch.equal(p.page_ids[:, p.rows[1][0]], original))
            with self.assertRaisesRegex(ValueError, "KV requires"):
                p.reserve([16 * 144 + 1, 16])
            self.assertEqual((p.used, p.borrowed), (145, 96))
            p.release([1])
            self.assertEqual(p.slots, [3] * 48)
            self.assertTrue(torch.equal(p.page_ids[:, 0], original))
            owned = torch.cat((p.units[p.state[:, 0] != -2].flatten(), p.pairs.flatten(), p.free))
            self.assertTrue(torch.equal(owned.sort().values, torch.arange(len(p.storage), device="cuda")))
            p.admit(1)
            p.release([1, 0])
        p.release([])
        self.assertEqual((p.used, p.borrowed), (0, 0))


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
    def test_single_token_gqa(self):
        # A larger query bound selects ordinary causal FA2 on the same data.
        lengths = torch.tensor([1, 15, 16, 17, 63, 64, 65, 129], device="cuda", dtype=torch.int32)
        batch = len(lengths)
        starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
        q = torch.randn(batch, 32, 128, device="cuda", dtype=torch.half)
        k, v = q[:, :4].contiguous(), q[:, 4:8]
        pages = torch.randperm(batch * 9, device="cuda", dtype=torch.int32).view(batch, 9)
        kv = q.new_empty((3, 2, 24, 16, 4, 128)).normal_()
        pages = (pages // 24) * 48 + pages % 24
        pos = lengths.long() - 1
        slots = pages[starts[:-1].long(), pos // 16].long() * 16 + pos % 16
        args = (q, k, v, kv, slots, starts, lengths, pages)
        ref = torch.ops.vmini.attention(*args, 2)
        actual = torch.ops.vmini.attention(*args, 1)
        self.assertTrue(torch.equal(actual.view(torch.int16), ref.view(torch.int16)))

    @torch.inference_mode()
    def test_bitwise_logits(self):
        model = self.model
        pool = model.pool
        prompt = CODE * 4
        pool.begin(1)
        try:
            full = model._step([prompt], [0], [len(prompt)])
        finally:
            pool.release([])
        pool.begin(2)
        try:
            model._step([FRANCE, prompt[:-1]], [0, 0], [len(FRANCE), len(prompt)-1])
            split = model._step([[13], prompt[-1:]], [len(FRANCE), len(prompt)-1],
                                [len(FRANCE)+1, len(prompt)])
            self.assertTrue(torch.equal(full[0].view(torch.int16), split[1].view(torch.int16)))
        finally:
            pool.release([])

    @torch.inference_mode()
    def test_expert_cache(self):
        # Force all experts through progressively smaller noncontiguous banks.
        p, layer = self.model.pool, self.model.layers[0]
        x = torch.randn(16, 2048, device="cuda", dtype=torch.float16)
        gate = torch.eye(16, dtype=torch.float16, device="cuda").repeat_interleave(8, 1)
        def run():
            return torch.ops.vmini.moe(x, gate.clone(), *layer.w13, *layer.w2, *p.layer(0))

        ref = run()
        p.begin(1)
        try:
            for slots in (127, 112, 96):
                p.reserve([16 * 72 * (128 - slots)])
                self.assertEqual(sum(p.slots), 48 * slots)
                slots = p.slots[0]
                self.assertTrue(torch.equal(run().view(torch.int16), ref.view(torch.int16)))
                ids = p.state[0, 0, :slots].long().cpu()
                self.assertEqual(ids.unique().numel(), slots)
                packed = p.arena[p.units[0, :slots].long()].cpu()
                self.assertTrue(torch.equal(packed[:, :2].flatten(1), layer.w13[0][ids].flatten(1)))
                self.assertTrue(torch.equal(packed[:, 2], layer.w2[0][ids].flatten(1)))
        finally:
            p.release([])

    @torch.inference_mode()
    def test_marlin_tile_boundaries(self):
        layer = self.model.layers[0]
        ops = torch.ops.vmini
        x = torch.randn(2049, 2048, device="cuda", dtype=torch.float16)
        gate = torch.randn(2049, 128, device="cuda", dtype=torch.float16)
        # Use the 16-row kernels as reference. Force non-adjacent W13 units
        # and repeated slot reuse in each of the larger MoE launches.
        ids = torch.arange(21, device="cuda", dtype=torch.int32).view(3, 7).T.contiguous()
        state = ids.new_full((2, 7), -1)
        arena = self.model.pool.arena.new_empty((21, self.model.pool.arena.size(1)))
        def moe(a, g, bank):
            return ops.moe(a, g, *layer.w13, *layer.w2, *bank)
        ref = torch.cat([moe(a, g, self.model.pool.layer(0))
                         for a, g in zip(x.split(511), gate.split(511))])
        linear = torch.cat([ops.linear(a, *layer.qkv) for a in x.split(511)])
        for n in (511, 512, 513, 2047, 2048, 2049):
            y = moe(x[:n], gate[:n], (ids, state, arena))
            qkv = ops.linear(x[:n], *layer.qkv)
            self.assertTrue(torch.equal(y.view(torch.int16), ref[:n].view(torch.int16)), n)
            self.assertTrue(torch.equal(qkv.view(torch.int16), linear[:n].view(torch.int16)), n)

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
    def test_00_resident_ages_and_returned_holes(self):
        p = self.model.pool
        self.assertTrue(all(p.direct))
        p.begin(1)
        try:
            layer = self.model.layers[0]
            x = torch.zeros(1, 2048, dtype=torch.float16, device="cuda")
            gate = torch.arange(128, dtype=torch.float16, device="cuda").view(1, -1)
            torch.ops.vmini.moe(x, gate, *layer.w13, *layer.w2, *p.layer(0))
            self.assertTrue((p.state[0, 1, 120:] == 0).all())
            self.assertTrue((p.state[0, 1, :120] == 1).all())
            p.reserve([17])
            self.assertFalse(p.direct[0])
            self.assertNotIn(119, p.state[0, 0].tolist())
        finally:
            p.release([])
        self.assertFalse(p.direct[0])
        self.assertEqual(p.state[0, 0, -1].item(), -1)

    @torch.inference_mode()
    def test_round_robin_lru_and_reuse(self):
        p = self.model.pool
        gate = torch.eye(16, dtype=torch.float16, device="cuda").repeat_interleave(8, 1)
        x = torch.randn(16, 2048, dtype=torch.float16, device="cuda")
        def run(i):
            l = self.model.layers[i]
            return torch.ops.vmini.moe(x, gate.clone(), *l.w13, *l.w2, *p.layer(i))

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
    def test_page_locality_and_partial_release(self):
        p = self.model.pool
        p.begin(3)
        try:
            table = p.reserve([32 * 16, 25 * 16, 5 * 16])
            for i, width in enumerate((32, 25, 5)):
                # One page per layer and position. K and V share a unit,
                # and a request exclusively owns all the units it addresses.
                ids = table[:, i, :width].flatten()
                self.assertTrue((ids % 48 < 24).all())
                self.assertEqual(ids.unique().numel(), 48 * width)
                units = p.pairs[p.rows[i]].flatten().sort().values
                self.assertTrue(torch.equal((ids // 48).unique(), units))
            self.assertTrue((table[0, 0, 1:24] - table[0, 0, :23] == 1).all())
            p.release([1, 2])
            grown = p.reserve([26 * 16, 5 * 16])
            self.assertTrue(torch.equal(table[:, 1, :25], grown[:, 0, :25]))
            self.assertTrue(torch.equal(table[:, 2, :5], grown[:, 1, :5]))
        finally:
            p.release([])

    @torch.inference_mode()
    def test_incremental_offsets(self):
        p = self.model.pool
        p.begin(2)
        try:
            old = p.reserve([16, 16])
            for n in range(2, 27):
                pages = p.reserve([n * 16, 16])
                self.assertTrue(torch.equal(old[:, 0, :n-1], pages[:, 0, :n-1]))
                self.assertTrue(torch.equal(old[:, 1, 0], pages[:, 1, 0]))
                self.assertEqual(pages[0, 0, n-1].item() % 48, (n-1) % 24)
                self.assertEqual(pages[:, 0].unique().numel(), 48 * n)
                old = pages
            p.release([0])
            self.assertTrue(torch.equal(p.reserve([26 * 16])[:, 0], old[:, 0]))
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
