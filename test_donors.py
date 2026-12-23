"""CPU checks for tail selection and ownership, no model or GPU required."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

# Import the allocator without loading Triton via vmini.__init__.
spec = importlib.util.spec_from_file_location("pool", Path(__file__).parent / "vmini/pool.py")
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)


class TailSelection(unittest.TestCase):
    def make(self, batch, base=0, slots=128):
        # Exercise real metadata operations on CPU, omitting the payload.
        def cpu(fn):
            return lambda *args, **kwargs: fn(*args, **dict(kwargs, device="cpu"))
        empty = torch.empty
        with patch.object(torch.cuda, "current_stream", return_value=None), \
             patch.object(torch, "arange", cpu(torch.arange)), \
             patch.object(torch, "full", cpu(torch.full)), \
             patch.object(torch, "empty", lambda shape, **kw: empty((shape[0], 0, 2), dtype=kw["dtype"])):
            p = pool.Pool(slots, base)
            p.begin(batch)
        return p

    def check_units(self, p):
        live = p.state[:, 0] != -2
        units = torch.cat((p.free, p.pairs.flatten(), p.units[live].flatten()))
        self.assertEqual(units.numel(), len(p.storage))
        self.assertTrue(torch.equal(units.sort().values, torch.arange(len(p.storage))))
        self.assertEqual(live.sum(1).tolist(), p.slots)
        self.assertEqual(p.borrowed, 48 * p.max_slots - sum(p.slots))

    def test_floor_order_and_merge(self):
        self.assertEqual(len(pool.FLOORS), 31)
        self.assertTrue(all(len(f) == 48 and sum(f) <= 4608 for f in pool.FLOORS))
        slots = [128] * 48
        # Same initial widths: batch 1 prefers layer 6, batch 32 layer 18.
        for floors, layer in [(pool.FLOORS[0], 6), (pool.FLOORS[-1], 18)]:
            moves = pool._tail_moves(slots, floors, 1, 1536)
            self.assertEqual(moves, [(layer, j) for j in (127, 126, 125, 124)])
        # Only two donors. Merge the second turn of layer 3 into its first.
        floors = [128] * 48
        floors[3], floors[7] = 119, 125
        expected = [(3, i) for i in range(127, 121, -1)] + [(7, i) for i in (127, 126, 125)]
        self.assertEqual(pool._tail_moves(slots, floors, 8, 9), expected)
        with self.assertRaises(ValueError):
            pool._tail_moves(slots, floors, 10, 9)

    def test_quantum_and_lifo(self):
        p = self.make(2)
        p.state[:, 1] = torch.arange(128)
        heat = p.state[:, 1].clone()
        old = p.units.clone()
        table = p.reserve([16, 16], batch_size=1)
        self.assertEqual(p.history, [(6, j) for j in (127, 126, 125, 124)])
        self.assertTrue(torch.equal(p.pairs.flatten(), old[6, 124:].flip(0).flatten()[:4]))
        self.assertFalse(p.layer(6)[3])
        self.assertTrue(p.layer(7)[3])
        self.assertEqual(len(p.free), 8)
        p.reserve([16, 80])
        self.assertEqual((p.borrowed, len(p.free)), (4, 0))
        p.reserve([16, 81])
        self.assertEqual(p.borrowed, 8)
        self.check_units(p)
        p.release([0])
        self.assertEqual(p.history, [(6, 127)])
        self.assertEqual(p.state[6, 0, 124:128].tolist(), [-1, -1, -1, -2])
        self.assertTrue(torch.equal(p.reserve([16])[:, 0], table[:, 0]))
        self.check_units(p)
        p.release([])
        self.assertFalse(p.layer(6)[3])
        self.assertEqual(p.borrowed, 0)
        self.assertTrue(torch.equal(p.state[:, 1], heat))
        self.check_units(p)

    def test_global_capacity_and_rollback(self):
        p = self.make(32, base=31)
        self.assertEqual(p.capacity, 2335)
        with patch.object(torch.nn.functional, "pad", side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                p.reserve([1] * 32)
        self.assertTrue(all(p.direct))
        self.assertEqual((p.used, p.borrowed), (0, 0))
        p.reserve([1] * 32)
        self.assertEqual(p.history[0], (18, 127))
        p.reserve([16 * 2304] + [1] * 31)
        self.assertEqual(sum(p.slots), 4608)
        self.assertTrue(all(s >= f for s, f in zip(p.slots, pool.FLOORS[-1])))
        with self.assertRaises(ValueError):
            p.reserve([16 * 2304 + 1] + [1] * 31)
        self.check_units(p)
        p.release([])
        self.check_units(p)

    def test_small_bank(self):
        p = self.make(1, slots=3)
        p.reserve([p.capacity * 16])
        self.assertEqual(p.slots, [1] * 48)
        self.check_units(p)
        p.release([])
        self.check_units(p)


if __name__ == "__main__":
    unittest.main()
