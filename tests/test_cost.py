# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the host estimator, including two simultaneous decisions."""
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from vmini import cost


class CostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = TemporaryDirectory()
        cls.addClassCleanup(out.cleanup)
        src = Path(cost.__file__).resolve().parents[1] / "csrc/cost.cpp"
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                        src, "-o", Path(out.name) / "libcost.so"], check=True)
        path = patch.object(cost, "__file__", str(Path(out.name) / "cost.py"))
        path.start()
        cls.addClassCleanup(path.stop)

    def setUp(self):
        self.pred = cost.Predictor()
        self.state = np.zeros((48, 2, 128), np.int32)
        self.state[:, 0] = np.arange(128)
        self.heat = np.zeros((48, 32, 128), np.float32)
        self.last = np.zeros((48, 128), np.int32)
        self.mask = np.zeros_like(self.heat, dtype=np.uint8)
        self.mask[:, :, :8] = 1
        self.ids = tuple(range(32))

    def bind(self, slots):
        self.pred.snapshot([slots] * 48, self.state, self.heat, self.last, self.mask, self.ids)

    def test_decode_tile_boundary(self):
        self.bind(128)
        for n, tiles in [(1, 8), (16, 8), (17, 16), (32, 16)]:
            ids = self.ids[:n]
            ms = self.pred.estimate(ids, (1,) * n, ids, 6144)
            self.assertEqual(ms, 48 * (19 + 28 + 5 * tiles + 8 * n // 22) / 1000)

    def test_parallel_quotes_read_only(self):
        self.heat[1:] = 1
        self.state[0, 1, 0] = 42
        arrays = (self.state, self.heat, self.mask, self.last)
        original = [a.tobytes() for a in arrays]
        self.bind(16)
        args = [(self.ids, (1,) * 32, self.ids, s) for s in (48, 767, 768)]
        args.append(((32,), (1024,), (0, 32), 769))  # new prompt with an idle incumbent
        expected = [self.pred.estimate(*a) for a in args]
        self.assertNotEqual(expected[1], expected[2])
        with ThreadPoolExecutor(2) as pool:
            observed = list(pool.map(lambda a: self.pred.estimate(*a), args * 32))
        self.assertEqual(observed, expected * 32)
        self.assertEqual([a.tobytes() for a in arrays], original)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            self.pred.snapshot([1] * 48, self.state, self.heat[:, :1], self.last, None, self.ids)
        self.bind(16)
        for lengths, target in [((0,), 48), ((), 48), ((1,), 47), ((1,), 6145), ((2**32+1,), 48)]:
            with self.assertRaises(ValueError):
                self.pred.estimate((0,), lengths, (0,), target)
        self.heat[0, 0, 0] = np.nan
        self.bind(16)
        with self.assertRaises(ValueError):
            self.pred.estimate((0,), (1,), (0,), 767)
