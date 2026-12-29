# SPDX-License-Identifier: Apache-2.0
"""Exercise the public online loop and loan decisions without CUDA."""
import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from vmini import online, policy
from vmini.scheduler import Scheduler


class LoanTests(unittest.TestCase):
    def setUp(self):
        self.pool = SimpleNamespace(capacity=72, base_pages=0, slots=[8] * 48, state=Mock(),
                                    borrowed=1, used=1, history=[0])
        for name in ("Predictor", "Frame", "_pin", "_bind"):
            stub = patch.object(policy, name)
            stub.start()
            self.addCleanup(stub.stop)
        self.control = policy.ComputePolicy(self.pool, (0, 0))
        self.addCleanup(self.control.close)
        self.pool.slots[0] -= 1

    def test_optional_loan_flips_with_cost_without_mutation(self):
        live = Scheduler()
        live.add(0, 1, 32)
        live.advance(1)
        live.add(1, 1, 32)
        original = pickle.dumps(live)
        for extra_cost, expected in [(100., 1), (0., 2)]:
            self.control.predictor.estimate.side_effect = lambda ids, *_, cost=extra_cost: cost * (len(ids) - 1)
            self.assertEqual(self.control.plan(live, self.pool, [0]), expected)
            self.assertEqual(pickle.dumps(live), original)
        self.assertEqual((self.control.compared, self.control.deferred), (2, 1))
        self.assertEqual((self.pool.borrowed, self.pool.history), (1, [0]))

    def test_mandatory_write_calibrates_only_after_join(self):
        live = Scheduler()
        live.add(0, 16, 32)
        live.advance(1)
        self.control.predictor.estimate.return_value = 200.
        self.assertEqual(self.control.plan(live, self.pool, [0]), 2)
        self.assertIsNone(self.control.nominal)
        with self.assertRaises(RuntimeError):
            self.control.plan(live, self.pool, [0])
        self.control.join()
        step = live.advance(2)
        self.control.observe(step, 2 * self.control.nominal, 0, (1., 1., 1.))
        self.assertEqual((self.control.forced, self.control.scales), (1, [1., 2.]))

    def test_outstanding_reservation_cannot_be_revoked(self):
        live = Scheduler()
        live.add(0, 1025, 1030)
        live.advance(65)
        self.pool.used, self.pool.borrowed = 64, 43
        self.assertEqual(self.control.plan(live, self.pool, [0]), 72)
        self.control.predictor.estimate.assert_not_called()


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock(context=2048, cpu_team=None, stop={101})
        self.model.pool.capacity = 66
        self.model._step.side_effect = lambda chunks, *_: np.eye(128)[[row[-1] + 1 for row in chunks]]

    def test_chunk_skips_blocked_decode_and_honors_eos(self):
        # The second request arrives after the first prefill. Its final chunk
        # frees room for the first request's blocked page-boundary write.
        clock = iter(range(100))
        with patch.object(online, "perf_counter", lambda: next(clock)):
            rows = online.run(self.model, [[2] * 16, [100] * 1025], [0, 3], 3, 2048, None)
        self.assertEqual(rows, [[3, 4, 5], [101]])
        calls = self.model._step.call_args_list
        self.assertEqual(calls[1].args[-1], [1])
        self.assertEqual(calls[2].args[1], [1024])
        self.model.pool.release.assert_called_with([])

    def test_failure_releases_pages(self):
        self.model.pool.capacity = 1
        with self.assertRaisesRegex(ValueError, "capacity exhausted"):
            online.run(self.model, [[2] * 16], None, 2, 32, None)
        self.model.pool.release.assert_called_with([])

    def test_invalid_requests_never_reach_pool(self):
        for times in [[1, 0], [0], [0, -1], [0, float("nan")]]:
            with self.assertRaises(ValueError):
                online.run(self.model, [[1], [2]], times, 3, 32, None)
        self.model.pool.begin.assert_not_called()
