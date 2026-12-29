# SPDX-License-Identifier: Apache-2.0
"""Check CPU refills against one real, fully resident MoE layer on an A10."""
import os
import unittest
from contextlib import nullcontext

import torch

from moe_fixture import ExpertLayer
from vmini import cpu_experts as cpu
from vmini.selection import Selection

ops = torch.ops.vmini


class TestRefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ExpertLayer()

    @torch.inference_mode()
    def check(self, ids, owners, target, expected, *, hot=None, layers=1, batch=None,
              wide=False, standalone=False, fail=False):
        model = self.model
        n, slots = len(ids), len(owners)
        x = torch.randn(n, 2048, device=model.gpu, dtype=torch.half)
        gate = x.new_full((n, 128), -8.)
        gate.scatter_(1, torch.tensor(ids, device=model.gpu), 8.)
        ref = ops.moe(x, gate, *model.params, *model.full).view(torch.int16)
        self.assertTrue(ref.view(torch.half).isfinite().all())

        addr, state, storage = model.partial(owners, layers)
        batch = n if batch is None else batch
        self.assertEqual(n % batch, 0)
        starts = torch.arange(batch + 1, device=model.gpu, dtype=torch.int32) * (n // batch)
        sel = Selection(model.gpu)
        sel.begin(batch)
        for e, score in (hot or {}).items():
            sel.heat[:layers, 0, e] = score
        counters = cpu.new_counters(model.gpu)

        def forward(layer=0, step=0):
            y = ops.hybrid_moe(x, gate, *model.params, addr[layer], state[layer], storage, False,
                               starts, sel.heat, sel.last, step, layer, model.packed, counters, wide)
            return y.view(torch.int16)

        affinity = os.sched_getaffinity(0)
        with cpu.workers(model.gpu, model.team):
            if fail:
                # A failure between W13 and W2 must leave the destination invalid.
                index = (0, owners.index(-1), 2)
                original = addr[index].clone()
                addr[index] = len(storage)
                with self.assertRaisesRegex(RuntimeError, "DMA unit out of range"), cpu.refill_scope(state):
                    forward()
                self.assertEqual(state[0, 0, :slots].tolist(), owners)
                addr[index] = original
                counters.zero_()
                sel.begin(batch)
            with nullcontext() if standalone else cpu.refill_scope(state):
                if layers > 1:
                    with self.assertRaisesRegex(RuntimeError, "Nested"):
                        ops.refill_scope(state, True)
                outputs = [forward(i) for i in range(layers)]
                if layers > 1:
                    with self.assertRaisesRegex(RuntimeError, "Unexpected or repeated"):
                        forward()
            if layers > 1:
                with self.assertRaisesRegex(RuntimeError, "Mismatched"):
                    ops.refill_scope(state, False)

            for y in outputs:
                self.assertTrue(torch.equal(y, ref))
            self.assertEqual(state[:layers, 0, :slots].tolist(), [target] * layers)
            model.check_cache(addr, state, storage)
            for s, e in enumerate(target):
                if e != owners[s]:
                    self.assertTrue(state[:layers, 1, s].eq(0).all())
            stats = cpu.read_counters(counters)
            keys = ("cpu_routes", "cpu_experts", "dma_refills", "cpu_refills")
            self.assertEqual([stats[k] for k in keys], [value * layers for value in expected])

            if all(set(row).issubset(target) for row in ids):
                for i in range(layers):
                    self.assertTrue(torch.equal(forward(i, 1), ref))
                after = cpu.read_counters(counters)
                for k in ("misses", "cpu_refills"):
                    self.assertEqual(after[k], stats[k])

            if layers > 1:
                # Reuse as KV immediately after another sweep, with no host fence.
                state[:layers, 0, :slots] = state.new_tensor(owners)
                with cpu.refill_scope(state):
                    for i in range(layers):
                        forward(i, 2)
            storage.fill_(9)
        self.assertTrue(storage.eq(9).all())
        self.assertEqual(os.sched_getaffinity(0), affinity)

    def test_cpu_refill(self):
        hits = list(range(7))
        active = hits + [120]
        empty = hits + [-1]
        self.check([active], empty, active, (1, 1, 0, 1), standalone=True)
        self.check([active] * 2, empty, active, (2, 1, 0, 1))
        self.check([active], empty, active, (1, 1, 0, 1), layers=48)
        self.check([active], empty, active, (1, 1, 0, 1), fail=True)
        self.check([active], hits + [7], hits + [7], (1, 1, 0, 0), hot={7: 4.})

    def test_wide_refill(self):
        hits = list(range(7))
        cold = hits + [120]
        self.check([cold] * 2, hits + [-1], cold, (2, 1, 0, 1), batch=1, wide=True)

        # Keep all 160 rows and the free slot identical. With cold history
        # the CPU can handle the singleton. A higher EMA favors demand DMA.
        hot = hits + [7]
        owners, target = hot + [-1], hot + [120]
        rows = [hot] * 159 + [cold]
        self.check(rows, owners, target, (1, 1, 0, 1), batch=32, wide=True)
        self.check(rows, owners, target, (0, 0, 1, 0), hot={120: 4.}, batch=32, wide=True)

    def test_priority(self):
        cold = [[0, 1, 2, 3, 120, 121, 122, 123]]
        holes = [0, -1, 1, 2, -1, 3]
        self.check(cold, holes, [0, 122, 1, 2, 120, 3], (4, 4, 0, 2), hot={122: 1., 120: .5})
        self.check(cold, holes, [0, 120, 1, 2, 121, 3], (4, 4, 0, 2))  # Equal EMA, lower ID first.
        ids = [[0, 1, 2, 3, 4, 5, 120, 121]] + [list(range(7)) + [120]] * 15
        self.check(ids, [0, -1, 1, 2, 3, 4, 5, 6], [0, 120, 1, 2, 3, 4, 5, 6], (1, 1, 1, 0))
        empty, filled = [0, -1, 1, 2, 3, 4, 5, -1, 6], [0, 120, 1, 2, 3, 4, 5, 121, 6]
        self.check(ids, empty, filled, (1, 1, 1, 1))
        self.check(ids, empty, filled, (0, 0, 2, 0), batch=1)


if __name__ == "__main__":
    torch.manual_seed(946)
    unittest.main(verbosity=2)
