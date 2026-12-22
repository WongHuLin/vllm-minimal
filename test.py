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
        kv = q.new_empty((2, batch * 9, 16, 4, 128)).normal_()
        pos = lengths.long() - 1
        slots = pages[starts[:-1].long(), pos // 16].long() * 16 + pos % 16
        args = (q, k, v, kv, slots, starts, lengths, pages)
        ref = torch.ops.vmini.attention(*args, 2)
        actual = torch.ops.vmini.attention(*args, 1)
        self.assertTrue(torch.equal(actual.view(torch.int16), ref.view(torch.int16)))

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

    @torch.inference_mode()
    def test_marlin_tile_boundaries(self):
        layer = self.model.layers[0]
        ops = torch.ops.vmini
        x = torch.randn(2049, 2048, device="cuda", dtype=torch.float16)
        gate = torch.randn(2049, 128, device="cuda", dtype=torch.float16)

        def run(a, g):
            return ops.moe(a, g, *layer.w13, *layer.w2)

        # Chunks below 512 use the original 16-row reduction.
        ref = torch.cat([run(a, g) for a, g in zip(x.split(511), gate.split(511))])
        linear = torch.cat([ops.linear(a, *layer.qkv) for a in x.split(511)])
        for n in (511, 512, 513, 2047, 2048, 2049):
            y = run(x[:n], gate[:n])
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
