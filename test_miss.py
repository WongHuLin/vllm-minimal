"""Check all output bits and both GPU banks after repeated expert replacement."""
import os
from pathlib import Path

import torch
from safetensors import safe_open
from vmini.cpu_experts import CPUExperts, pack_experts
from vmini.weights import pack


@torch.inference_mode()
def run():
    torch.manual_seed(12457)
    torch.ops.load_library(str(Path(__file__).resolve().parent / "vmini/ops.so"))
    with safe_open(Path(os.environ["MODEL"]) / "model.safetensors", framework="pt", device="cpu") as f:
        def bank(*parts):
            rows = [pack(f.get_tensor, *(f"model.layers.0.mlp.experts.{e}.{p}_proj" for p in parts))
                    for e in range(128)]
            return tuple(torch.stack(col) for col in zip(*rows))

        w13, s13 = bank("gate", "up")
        w2, s2 = bank("down")
        packed = pack_experts(f.get_tensor, 0)
    host13, host2 = [w.cpu().pin_memory() for w in (w13, w2)]
    allow = torch.ones(128, dtype=torch.int32, device="cuda")
    last = allow.new_full((48, 128), -1)
    miss = allow.new_zeros((1, 48))
    stats = torch.empty(4, dtype=torch.float32)
    counters = allow.new_zeros(6)
    total = cases = elements = 0
    with CPUExperts(int(os.environ["V4_CPU_FIRST"]), int(os.environ.get("V4_SMT_OFFSET", 0))):
        for slots in (1, 7, 80, 96, 127):
            a, b = w13[:slots].clone(), w2[:slots].clone()
            state = allow.new_zeros((2, slots))
            state[0] = torch.arange(slots)
            for j, m in enumerate((16, 1, 15, 17, 32, 32, 33, 512, 2048)):
                batch = m if m <= 32 and j != 5 else 1
                starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * (m // batch)
                heat = torch.zeros((48, batch, 128), device="cuda")
                x = torch.randn(m, 2048, device="cuda", dtype=torch.float16)
                gate = torch.randn(m, 128, device="cuda", dtype=torch.float16)
                if m == 16:
                    gate.view(16, 16, 8).diagonal(dim1=0, dim2=1).add_(20)
                if m == 17:
                    gate[:, :8].add_(20)
                ref = torch.ops.vmini.moe(x, gate, w13, s13, w2, s2)
                for _ in range(2):
                    y = torch.ops.vmini.moe_offline(
                        x, gate, a, s13, b, s2, host13, host2, state, starts, heat,
                        last, miss, 0, 0, packed, allow, stats, counters)
                    assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), (slots, m)
                    owners = state[0].long()
                    assert owners.unique().numel() == slots
                    assert torch.equal(a, w13.index_select(0, owners)), (slots, m, "W13")
                    assert torch.equal(b, w2.index_select(0, owners)), (slots, m, "W2")
                    total += int(miss[0, 0])
                    elements += y.numel()
                cases += 1
            print("PASS", slots, "slots", counters.tolist(), flush=True)
    cpu, experts, calls, split, bypass, fused = counters.tolist()
    explicit = total - experts - bypass - fused
    assert 0 < cpu == experts and 0 < split <= calls and min(bypass, fused, explicit) > 0
    print("bitwise OK", cases * 2, "calls", elements, "elements", total, "misses", explicit, "explicit")


if __name__ == "__main__":
    run()
