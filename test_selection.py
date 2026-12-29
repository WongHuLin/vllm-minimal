# SPDX-License-Identifier: Apache-2.0
"""Single-layer GPU parity and request-local expert selection without model files."""

from pathlib import Path

import torch

from vmini.cpu_experts import new_counters, read_counters
from vmini.pool import Pool
from vmini.selection import Selection

gpu = "cuda"
ops = torch.ops.vmini
cases = [(1, 1), (4, 1), (16, 1), (32, 1), (33, 1), (5, 13), (32, 17), (32, 32)]


def bank(slots, h13, h2):
    units = torch.arange(384, dtype=torch.int32, device=gpu).reshape(3, 128).T.contiguous()
    state = units.new_zeros((2, 128))
    state[0] = torch.arange(128, device=gpu)
    state[0, slots:] = -2
    arena = units.new_empty((384, 196608))
    arena[units[:, :2].long()] = h13.cuda().view(128, 2, -1)
    arena[units[:, 2].long()] = h2.cuda().view(128, -1)
    return units[:slots], state, arena, False


def compare_moe():
    kw = {"device": gpu, "dtype": torch.half}

    def host(shape):
        return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32, pin_memory=True)

    w13, w2 = host((128, 128, 3072)), host((128, 48, 4096))
    weights = (w13, torch.rand(128, 16, 1536, **kw) / 32, w2, torch.rand(128, 6, 2048, **kw) / 32)
    full = bank(128, w13, w2)
    sel = Selection(gpu)
    checked = 0
    for case, (batch, tokens) in enumerate(cases):
        m = batch * tokens
        x = torch.randn(m, 2048, **kw)
        gate = torch.randn(m, 128, **kw)
        # Well-separated top 8. Repeat some IDs across tokens.
        ids = torch.arange(m * 8, device=gpu).view(m, 8) * 7 % 128
        gate.scatter_(1, ids, 10)
        ref = ops.moe(x, gate, *weights, *full)
        assert ref.isfinite().all()
        sel.begin(batch)
        starts = torch.arange(batch + 1, device=gpu, dtype=torch.int32) * tokens
        partial = bank(96, w13, w2)
        # Poison non-resident storage; stale units must never be read.
        partial[2][torch.arange(384, device=gpu) % 128 >= 96] = 0
        counters = new_counters(gpu)

        expected = torch.zeros((batch, 128), dtype=torch.float32)
        active = torch.zeros((m, 128), dtype=torch.float32)
        active.scatter_(1, ids.cpu(), 1.0)
        for t in range(2):
            actual = ops.hybrid_moe(
                x, gate, *weights, *partial, starts, sel.heat, sel.last, t, 0, None, counters
            )
            assert torch.equal(ref.view(torch.int16), actual.view(torch.int16)), (case, t)
            checked += ref.numel()
            for item in active.reshape(batch, tokens, 128).unbind(1):
                expected = expected * 0.9170040432 + item
            assert torch.equal(sel.heat[0].cpu(), expected)
            assert torch.equal(sel.last[0].cpu(), torch.where(active.sum(0) > 0, t, -1))
        keep = list(range(batch - 1, -1, -2))
        shrunk = sel.resize(keep, 1).cpu()
        assert torch.equal(shrunk[0, :-1], expected[keep]) and not shrunk[:, -1].count_nonzero()

    # Low-scoring repeats still bypass the cache, even at 16 rows.
    starts = torch.arange(17, dtype=torch.int32, device=gpu)
    gate = torch.zeros(16, 128, **kw)
    gate[:, 120:] = 10
    x = torch.randn(16, 2048, **kw)
    ref = ops.moe(x, gate, *weights, *full)
    partial = bank(8, w13, w2)
    ids = partial[1][0, :8]
    sel.begin(16)
    sel.heat[0, :, :8].fill_(4.0)
    counters = new_counters(gpu)

    def step(t):
        y = ops.hybrid_moe(x, gate, *weights, *partial, starts, sel.heat, sel.last, t, 0, None, counters)
        assert torch.equal(y.view(torch.int16), ref.view(torch.int16))

    step(0)
    assert ids.tolist() == list(range(8))
    stats = read_counters(counters)
    assert stats["activations"] == stats["misses"] == 8
    assert stats["read_only_single_tile"] == stats["read_only"] == 8
    sel.heat.zero_()
    step(1)
    assert ids.tolist() == list(range(120, 128))
    step(2)
    stats = read_counters(counters)
    assert stats["activations"] == 24 and stats["misses"] == 16
    assert stats["read_only_single_tile"] == stats["read_only"] == stats["dma_refills"] == 8
    assert stats["cpu_refills"] == 0
    print("PASS EMA repeated read-through, DMA replacement and reuse")
    return checked


def check_donors():
    sel = Selection(gpu)
    sel.begin(1)
    sizes = [12] * 48
    state = torch.zeros(48, 2, 12, device=gpu, dtype=torch.int32)
    state[:, 0] = torch.arange(12, device=gpu)
    assert sel.choose(3, sizes, state, True) == [0, 1, 2]
    # Concentrate on the cold layer down to the wave bound of eight slots.
    sel.heat.fill_(1)
    sel.heat[9].zero_()
    donors = sel.choose(5, sizes, state, False)
    assert donors[:4] == [9] * 4 and donors[4] != 9
    state[4, 0, 1] = -1
    assert sel.choose(1, sizes, state, False) == [4]


def check_pool():
    p = Pool(8, 1)
    p.begin(4)
    p.reserve([16] * 4)
    p.selection.heat[0].fill_(1)
    p.selection.heat[1, 1].fill_(1)
    p.reserve([17] * 4)
    p.release([3, 0])
    assert p.selection.heat.shape == (48, 2, 128) and not p.selection.heat[1].count_nonzero()
    assert torch.all(p.selection.heat[0] == 1)
    p.admit(2)
    assert p.selection.heat.shape == (48, 4, 128)
    assert not p.selection.heat[:, 2:].count_nonzero()
    p.reserve([18, 18, 1, 1])
    p.release([])
    assert not p.borrowed and not p.history and p.slots == [8] * 48
    assert not p.selection.heat.numel()


if __name__ == "__main__":
    torch.manual_seed(304)
    torch.ops.load_library(str(Path(__file__).resolve().parent / "vmini/ops.so"))
    with torch.inference_mode():
        check_donors()
        check_pool()
        print("PASS FP16 elements", compare_moe())
