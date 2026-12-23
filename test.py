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
        # Exercise the actual GPU planner with non-adjacent W13 units. Heat
        # and slot owners are checked independently of the numerical result.
        layer = self.model.layers[0]
        slots = 96
        units = torch.arange(3 * slots, dtype=torch.int32, device="cuda").view(3, slots).T.contiguous()
        arena = self.model.pool.arena.new_empty((3 * slots, 196608))
        state = units.new_zeros((2, 128))
        state[0].fill_(-2)
        state[0, :slots] = -1
        heat = state[1].view(torch.float32)
        def run(ids):
            m = len(ids)
            gate = torch.zeros(m, 128, device="cuda", dtype=torch.half)
            gate.scatter_(1, torch.tensor(ids, device="cuda"), 8)
            x = torch.randn(m, 2048, device="cuda", dtype=torch.float16)
            def apply(bank):
                return torch.ops.vmini.moe(x, gate.clone(), *layer.w13, *layer.w2, *bank)
            ref = apply(self.model.pool.layer(0))
            y = apply((units, state, arena))
            self.assertTrue(torch.equal(y.view(torch.int16), ref.view(torch.int16)))

        run(torch.arange(96).view(12, 8).tolist())
        self.assertEqual(state[0, :96].tolist(), list(range(96)))
        self.assertTrue(torch.allclose(heat[:96], torch.full_like(heat[:96], 1/96)))
        heat.fill_(0)
        heat[:96] = 1.0
        # Single-use cold experts bypass; the resident bank stays intact.
        run([list(range(96, 104))])
        self.assertEqual(state[0, :96].tolist(), list(range(96)))
        self.assertAlmostEqual(heat[0].item(), 0.94, places=6)
        self.assertAlmostEqual(heat[96].item(), 0.125, places=6)
        # Protect a hit. Repeated misses are admitted in ID order.
        run([[0, 99, 98, 97, 96, 111, 112, 113]] * 2)
        self.assertEqual(state[0, :8].tolist(), [0, 96, 97, 98, 99, 111, 112, 113])
        run(torch.arange(128).view(16, 8).tolist())
        owners = state[0, :slots].long().cpu()
        self.assertEqual(owners.unique().numel(), slots)
        packed = arena[units.long()].cpu()
        self.assertTrue(torch.equal(packed[:, :2].flatten(1), layer.w13[0][owners].flatten(1)))
        self.assertTrue(torch.equal(packed[:, 2], layer.w2[0][owners].flatten(1)))
        before = heat.clone()
        run(torch.arange(128).view(16, 8).repeat(9, 1).tolist())
        self.assertTrue(torch.equal(before, heat))

    @torch.inference_mode()
    def test_marlin_tile_boundaries(self):
        layer = self.model.layers[0]
        ops = torch.ops.vmini
        x = torch.randn(2049, 2048, device="cuda", dtype=torch.float16)
        gate = torch.randn(2049, 128, device="cuda", dtype=torch.float16)
        # Use the 16-row kernels as reference. Force non-adjacent W13 units
        # and repeated slot reuse in each of the larger MoE launches.
        ids = torch.arange(21, device="cuda", dtype=torch.int32).view(3, 7).T.contiguous()
        state = ids.new_zeros((2, 128))
        state[0].fill_(-1)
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
    def test_00_tail_and_reuse(self):
        p = self.model.pool
        old = p.units.clone()
        p.begin(32)
        try:
            p.reserve([16] * 32)
            self.assertEqual(p.history[:4], [(18, s) for s in (127, 126, 125, 124)])
            self.assertTrue(torch.equal(p.pairs.flatten()[2:14], old[18, 124:128].flip(0).flatten()))
            self.assertFalse(p.direct[18])
            self.assertEqual(p.slots[18], 124)
            # Occupied KV must survive an MoE miss and partial return.
            p.storage[p.pairs.flatten().long()] = 37
            x = torch.randn(16, 2048, device="cuda", dtype=torch.float16)
            gate = torch.eye(16, dtype=torch.float16, device="cuda").repeat_interleave(8, 1)
            l = self.model.layers[18]
            y = torch.ops.vmini.moe(x, gate.clone(), *l.w13, *l.w2, *p.layer(18))
            saved = p.pairs[1:3].clone()
            p.release([1, 2])
            self.assertTrue(torch.equal(p.pairs, saved))
            self.assertEqual(p.borrowed, 1)
            self.assertEqual(p.state[18, 0, 126].item(), -1)
            z = torch.ops.vmini.moe(x, gate.clone(), *l.w13, *l.w2, *p.layer(18))
            self.assertTrue(torch.equal(y.view(torch.int16), z.view(torch.int16)))
            self.assertTrue((p.storage[saved.flatten().long()] == 37).all())
            all_units = torch.cat((p.units[p.state[:, 0] != -2].flatten(), saved.flatten(), p.free))
            self.assertEqual(all_units.unique().numel(), len(p.storage))
            self.assertEqual(all_units.numel(), len(p.storage))
        finally:
            p.release([])
        self.assertEqual(p.slots, [128] * 48)
        self.assertFalse(p.direct[18])
        self.assertEqual(p.state[18, 0, -1].item(), -1)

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
    def test_capacity_and_failure(self):
        p = self.model.pool
        p.begin(1)
        try:
            p.reserve([16 * p.capacity])
            self.assertEqual(sum(p.slots), 4608)
            self.assertEqual(p.borrowed, 1536)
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
