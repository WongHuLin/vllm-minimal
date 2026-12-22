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

    def test_invalid_input(self):
        for prompts in ([], [[]], [[-1]], [[151936]]):
            with self.assertRaises(ValueError):
                self.model.generate(prompts)


if __name__ == "__main__":
    unittest.main(verbosity=2)
