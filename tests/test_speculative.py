# SPDX-License-Identifier: Apache-2.0
import pickle
import unittest
from unittest.mock import patch

from vmini.scheduler import Scheduler
from vmini.speculative import advance, limits, verified


class InPageTests(unittest.TestCase):
    def test_limits(self):
        fifo = Scheduler()
        lengths = [64, 64, 19, 64, 12]
        for i in (3, 1, 2, 0, 4):
            fifo.add(i, [13, 15, 16, 11, 10][i], lengths[i])
        prefill = fifo.advance(8)
        self.assertEqual(limits(prefill, lengths), (0,) * 5)
        step = fifo.advance(8)
        self.assertEqual(step.contexts, (12, 16, 17, 14, 11))
        self.assertEqual(limits(step, lengths), (4, 0, 1, 2, 0))
        with patch("vmini.speculative.ROWS", 10):
            self.assertEqual(limits(step, lengths), (4, 0, 1, 0, 0))
        self.assertEqual(advance(fifo, step, [[1] * 5, [1], [8, 9], [2] * 3, [3]], set()), {2, 4})
        self.assertEqual([(q.id, q.computed) for q in fifo.running], [(3, 16), (1, 16), (0, 16)])
        self.assertEqual(fifo.logical, 3)

    def test_every_page_offset_matches_serial_decode(self):
        for ctx in range(16, 32):
            serial, speculative = Scheduler(), Scheduler()
            for fifo in (serial, speculative):
                fifo.add(0, ctx - 1, 64)
                fifo.advance(2)
            step = speculative.advance(2)
            k, = limits(step, [64])
            self.assertEqual(k, min(4, (-ctx) % 16))
            if k < 4:
                with self.assertRaises(ValueError):
                    advance(speculative, step, [[1] * (k + 2)], set())
            for _ in range(k + 1):
                self.assertEqual(serial.advance(2).used, step.used)
            advance(speculative, step, [[1] * (k + 1)], set())
            self.assertEqual(speculative.running, serial.running)

    def test_ragged_verification(self):
        drafts = [(1, 2, 3, 4), (), (8, 3), (2, 1, 8), (3, 9, 2), (4,)]
        predictions = [1, 2, 3, 4, 5, 6, 7, 3, 4, 2, 9, 8, 7, 3, 9, 2, 4, 4, 9]
        self.assertEqual(verified(drafts, predictions, {9}),
                         [[1, 2, 3, 4, 5], [6], [7], [2, 9], [3, 9], [4, 9]])
        for bad in (predictions[:-1], predictions + [9]):
            with self.assertRaises(ValueError):
                verified(drafts, bad, {9})
        with self.assertRaises(ValueError):
            verified([[0] * 5], [0] * 6, set())

    def test_commit_and_reject_are_atomic(self):
        fifo = Scheduler()
        fifo.add(0, 8, 100)
        fifo.add(1, 13, 16)
        with self.assertRaises(ValueError):
            advance(fifo, fifo.advance(2), [[1], [2]], set())
        step = fifo.advance(2)
        before = pickle.dumps(fifo)
        for bad in ([[1, 2], []], [[1, 2], [3, 4, 5]], [[1, 2], [9, 4]], [[1, 2]]):
            with self.assertRaises(ValueError):
                advance(fifo, step, bad, {9})
            self.assertEqual(pickle.dumps(fifo), before)
        outputs = verified([[1, 2, 3, 4], [8]], [1, 2, 7, 4, 6, 9, 1], {9})
        self.assertEqual(advance(fifo, step, outputs, {9}), {1})
        self.assertEqual(fifo.running[0].computed, 11)
        with self.assertRaisesRegex(ValueError, "Stale"):
            advance(fifo, step, outputs, {9})
        self.assertEqual(fifo.advance(2).contexts, (12,))

    def test_preemption_replays_committed_prefix_only(self):
        fifo = Scheduler()
        fifo.add(0, 15, 18)
        fifo.add(1, 10, 64)
        fifo.advance(2)
        step = fifo.advance(2)
        self.assertEqual(limits(step, [18, 64]), (0, 4))
        self.assertEqual(advance(fifo, step, [[1], [2, 3, 4]], set()), set())
        forced = fifo.advance(2)
        self.assertEqual(forced.victims, (1,))
        self.assertEqual(advance(fifo, forced, [[1]], set()), {0})
        replay = fifo.advance(2)
        self.assertEqual((replay.sample, replay.recomputed), ((False,), 13))
        self.assertEqual(limits(replay, [18, 64]), (0,))
        self.assertEqual(fifo.advance(2).contexts, (14,))
