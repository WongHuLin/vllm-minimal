# SPDX-License-Identifier: Apache-2.0
import pickle
import random
import unittest

from vmini.scheduler import Scheduler


class SchedulerTests(unittest.TestCase):
    def test_fifo_chunk_and_prompt_reservations(self):
        s = Scheduler()
        s.add(0, 16, 50)
        self.assertEqual(s.advance(1).sample, (True,))
        s.add(1, 1025, 1050)
        s.add(2, 1, 2)
        # Reserving all 65 prompt pages leaves no space for 0's decode.
        step = s.advance(66)
        self.assertEqual(step.admitted, (1,))
        self.assertEqual(step.ids, (1,))
        self.assertEqual(step.sample, (False,))
        self.assertEqual((step.logical, step.used, step.pending), (66, 65, 1))
        step = s.advance(68)
        self.assertEqual(step.ids, (0, 1, 2))
        self.assertEqual(step.contexts, (17, 1025, 1))
        self.assertEqual(step.finished, (2,))
        self.assertEqual(step.ready_ids, (0, 1))
        s.finish({0, 2})
        self.assertEqual(s.logical, 65)

    def test_forced_growth_and_replay(self):
        s = Scheduler()
        s.add(0, 16, 18)
        s.add(1, 16, 19)
        s.advance(2)
        state = pickle.dumps(s)
        keep = s.forecast(2, 3, 4)
        self.assertEqual(s.forced(2, 4), s.forecast(4, 1, 4)[0])
        self.assertEqual(pickle.dumps(s), state)
        self.assertEqual(keep[0].victims, (1,))
        self.assertEqual(keep[0].backlog, 16)
        self.assertTrue(keep[1].repair)
        self.assertEqual((keep[1].recomputed, keep[1].emitted), (16, 0))
        self.assertEqual(keep[2].contexts, (17,))
        self.assertEqual(keep[2].sample, (True,))

    def test_no_progress_is_reversible(self):
        s = Scheduler()
        s.add(0, 16, 36)
        s.advance(1)
        state = pickle.dumps(s)
        self.assertIsNone(s.advance(1))
        self.assertEqual(s.forecast(0, 4, 3), [])
        self.assertEqual(pickle.dumps(s), state)
        self.assertEqual(s.advance(2).contexts, (17,))

    def test_shadow_holds_new_arrivals_until_release(self):
        s = Scheduler()
        s.add(0, 1, 4)
        s.advance(1)
        s.add(1, 1, 4)
        steps = s.forecast(1, 3, 2)
        self.assertEqual([x.admitted for x in steps], [(), (), (1,)])
        self.assertEqual(s.logical, 1)

    def test_forecast_matches_live_steps(self):
        rng = random.Random(15)
        s = Scheduler()
        for rid in range(64):
            n = rng.randint(1, 140)
            s.add(rid, n, n + rng.randint(1, 32))
        for _ in range(64 * 32):
            if not s.running and not s.waiting:
                break
            cap = rng.randint(max(12, s.logical), 128)
            expected = s.forecast(cap, 1, 128)[0]
            actual = s.advance(cap)
            self.assertEqual(expected, actual)
            self.assertLessEqual(actual.used, actual.logical)
            self.assertLessEqual(actual.logical, cap)
            self.assertLessEqual(actual.batch, 32)
            self.assertLessEqual(actual.rows, 1024)
        self.assertFalse(s.waiting)
        self.assertEqual(s.logical, 0)
