# SPDX-License-Identifier: Apache-2.0
"""A10 multi-row MoE parity with repeated routes and non-contiguous W13."""
import torch

from moe_fixture import ExpertLayer
from vmini import cpu_experts as cpu
from vmini.selection import Selection

ops = torch.ops.vmini


@torch.inference_mode()
def compare(model, x, gate, owners, widths, wide=True):
    m, slots = len(x), len(owners)
    assert sum(widths) == m and len(widths) <= 32
    ref = ops.moe(x, gate, *model.params, *model.full)
    assert ref.isfinite().all()
    starts = torch.tensor([0, *widths], device=x.device).cumsum(0, dtype=torch.int32)
    sel = Selection(x.device)
    sel.begin(len(widths))
    expected_heat = sel.heat.clone()
    expected_last = sel.last.clone()
    ops.hybrid_moe(x, gate, *model.params, *model.full, starts, expected_heat,
                   expected_last, 5, 0, None, cpu.new_counters(x.device))
    addr, state, storage = model.partial(owners)

    def run(step):
        counters = cpu.new_counters(x.device)
        y = ops.hybrid_moe(x, gate, *model.params, addr[0], state[0], storage, False, starts,
                           sel.heat, sel.last, step, 0, model.packed, counters, wide)
        assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
        model.check_cache(addr, state, storage)
        return cpu.read_counters(counters)

    stats = run(5)
    assert torch.equal(sel.heat, expected_heat) and torch.equal(sel.last, expected_last)
    ids = gate.topk(8).indices
    active = set(ids.flatten().tolist())
    cold = active - set(owners)
    misses = len(cold)
    assert stats["misses"] == misses and stats["activations"] == len(active)
    if wide and m <= 288 and slots < 128:
        assert stats["cpu_eligible_calls"] == 1 and stats["dynamic_calls"] == bool(misses)
        assert stats["cpu_peak_routes"] == stats["cpu_routes"] <= m * 8
    elif m > 32 or slots == 128:
        assert not stats["cpu_eligible_calls"]
    if misses == 1:
        assert stats["cpu_routes"] in (0, int((ids == next(iter(cold))).sum()))
    after = run(6)
    assert after["misses"] == misses - stats["dma_refills"] - stats["cpu_refills"]
    return stats


@torch.inference_mode()
def check():
    torch.manual_seed(813)
    model = ExpertLayer()
    with cpu.workers(model.gpu, model.team):
        biggest = 0
        for n in (2, 5, 16, 31, 32, 33, 65, 128, 141, 160, 186, 256, 288, 289):
            x = torch.randn(n, 2048, device=model.gpu, dtype=torch.half)
            ids = (torch.arange(n * 8, device=x.device) % 128).view(n, 8)
            gate = x.new_full((n, 128), -8).scatter_(1, ids, 8.)
            b = min(32, (n + 4) // 5)
            widths = [n // b + int(i < n % b) for i in range(b)]
            stats = compare(model, x, gate, [0], widths)
            biggest = max(biggest, stats["cpu_routes"])
            print("PASS", n, "rows,", stats["cpu_routes"], "CPU routes")
            if n == 141:
                for owners in (list(range(128)), list(range(81)), [-1] * 64):
                    compare(model, x, gate, owners, widths)
                compare(model, x, gate, [0], widths, False)
            if n in (33, 160, 288):
                # A single expert spanning every tile must never be partitioned.
                gate[:, :] = gate[:1].clone()
                compare(model, x, gate, list(range(7)), widths)
        assert biggest > 256


if __name__ == "__main__":
    check()
