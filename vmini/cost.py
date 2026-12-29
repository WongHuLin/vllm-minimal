# SPDX-License-Identifier: Apache-2.0
"""Thread-safe MoE cost estimates over a frozen host snapshot."""
import ctypes as C
from pathlib import Path

import numpy as np


def _ptr(value, dtype, shape):
    array = np.ascontiguousarray(value, dtype=dtype)
    if array.shape != shape:
        raise ValueError(f"expected shape {shape}, got {array.shape}")
    # data_as retains array, including any temporary conversion, across the C call.
    return array.ctypes.data_as(C.c_void_p)


class Predictor:
    """Bind once before a decision. Concurrent estimates only read the bound inputs."""

    def __init__(self):
        fn = C.CDLL(str(Path(__file__).with_name("libcost.so"))).estimate_us
        i, p = C.c_int, C.c_void_p
        fn.argtypes = [i, i, p, p, p, p, p, p, i, i, p, p, i, p, i, p]
        fn.restype = i
        self._fn = fn
        self._snapshot = None
        self.gains = (1., 1., 1.)

    @property
    def gains(self):
        return tuple(self._gain)

    @gains.setter
    def gains(self, values):
        if len(values) != 3 or not all(0.1 <= x <= 8 for x in values):
            raise ValueError("expected CPU, compute and read-through multipliers")
        self._gain = (C.c_float * 3)(*values)

    def snapshot(self, slots, state, heat, last, recent, ids, history=None):
        """Borrow read-only NumPy arrays and donor history, oldest donor first."""
        batch = len(ids)
        lookup = {rid: j for j, rid in enumerate(ids)}
        if len(lookup) != batch or batch > 32 or state.ndim != 3:
            raise ValueError("invalid expert snapshot")
        pitch = state.shape[-1]
        hist = () if history is None else history
        self._snapshot = lookup, (
            pitch, batch, _ptr(slots, np.int32, (48,)),
            _ptr(state, np.int32, (48, 2, pitch)),
            _ptr(heat, np.float32, (48, batch, 128)),
            _ptr(last, np.int32, (48, 128)),
            None if recent is None else _ptr(recent, np.uint8, (48, batch, 128)),
            _ptr(hist, np.int32, (len(hist),)), len(hist),
        )

    def estimate(self, ids, lengths, running_ids, target_slots):
        """Total MoE milliseconds, including any CPU tail exposed after GPU work."""
        if self._snapshot is None:
            raise RuntimeError("snapshot required")
        lookup, args = self._snapshot
        n, owners = len(ids), len(running_ids)
        if (not 1 <= n <= owners <= 32 or n != len(lengths)
                or not 48 <= target_slots <= 48 * args[0]
                or any(not 1 <= k <= 16384 for k in lengths)):
            raise ValueError("invalid batch shape")
        index = (C.c_int * n)(*(lookup.get(k, -1) for k in ids))
        keep = index if running_ids == ids else (C.c_int * owners)(*(lookup.get(k, -1) for k in running_ids))
        us = self._fn(*args, n, index, (C.c_int * n)(*lengths), owners, keep, target_slots, self._gain)
        if us < 0:
            raise ValueError("invalid slot, expert or token count")
        return us / 1000
