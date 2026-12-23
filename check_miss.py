"""Single-layer CUDA test only. MODEL points to the Qwen3 GPTQ checkpoint.
Optional --capture reads one layer from the archived MATH64 verify18 directory.
In separate processes run --baseline /path/to/v3/ops.so first, then --compare.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics

import torch
from safetensors import safe_open
from vmini.weights import pack

MODE = "fuse_refill"
HERE = Path(__file__).resolve().parent


def tensors(layer):
    prefix = f"model.layers.{layer}.mlp.experts."
    with safe_open(Path(os.environ["MODEL"]) / "model.safetensors", framework="pt", device="cpu") as f:
        def stack(*parts):
            ws = [pack(f.get_tensor, *(f"{prefix}{e}.{p}_proj" for p in parts)) for e in range(128)]
            weight, scale = (torch.stack(col) for col in zip(*ws))
            return torch.empty_like(weight, device="cpu", pin_memory=True).copy_(weight), scale
        return (*stack("gate", "up"), *stack("down"))


def cases(capture, layer):
    if capture:
        import numpy as np
        for s in json.loads((capture / "manifest.json").read_text())["samples"]:
            if s["layer"] != layer:
                continue
            path = capture / s["file"]
            assert sha256(path.read_bytes()).hexdigest() == s["sha256"]
            with np.load(path, allow_pickle=False) as data:
                x = torch.from_numpy(data["x"]).cuda()
                gate = torch.from_numpy(data["logits"]).cuda()
                ids, owners = data["ids"].tolist(), data["owners"].tolist()
                y = torch.from_numpy(data["y"]).cuda()
                assert sum(e not in owners for line in ids for e in line) == s["miss_routes"]
                yield path.stem, x, gate, ids, owners, y, True
                # The archived layer is fully resident. Use the exact same input
                # and routing under controlled cold placements, not measured misses.
                if len(owners) == 128:
                    yield path.stem + "-96", x, gate, ids, owners[:96], y, True
                    yield path.stem + "-124", x, gate, ids, owners[:124], y, True
    if capture and layer != 23:
        return
    for m, repeats, slots, mask_all in [
            (1, 0, 96, True), (1, 1, 96, True), (4, 4, 96, True),
            (16, 16, 96, True), (17, 17, 96, True), (32, 16, 96, True),
            (32, 17, 96, True), (32, 32, 96, True), (32, 16, 96, False),
            (16, 16, 7, True), (4, 4, 1, True), (32, 32, 7, False),
            (512, 32, 96, True), (512, 33, 96, True),
            (2048, 48, 96, True), (2048, 49, 96, True)]:
        # Seven resident choices and one controlled repeated miss. For tiny banks,
        # force multiple waves, exercising noncontiguous units and reincarnated slots.
        selected = [[*range(7), 127 if t < repeats else 7] for t in range(m)]
        if not mask_all:
            selected = [[*range(5), 124, 125, 126 if t < repeats else 127] for t in range(m)]
        x = torch.randn(m, 2048, device="cuda", dtype=torch.float16)
        gate = x.new_full((m, 128), -8)
        gate.scatter_(1, torch.tensor(selected, device="cuda"),
                      x.new_tensor([8,7,6,5,4,3,2,1]).expand(m, 8))
        owners = list(range(slots))
        if slots >= 96:
            owners[-1] = -1
        yield f"m{m}-repeat{repeats}-s{slots}-all{int(mask_all)}", x, gate, selected, owners, None, mask_all


def advance(state, counts, mask):
    # Independent V3 slot order with bypassed experts omitted.
    owners, ages = map(list, state)
    hits = [i for i, e in enumerate(owners) if counts[e]]
    cold = sorted(set(counts) - set(owners))
    rest = sorted((i for i in range(len(owners)) if i not in hits),
                  key=lambda i: (owners[i] >= 0, -ages[i] if owners[i] >= 0 else 0, i))
    order = hits + rest
    ages = [0 if i in hits else min(a + 1, 10**9) for i, a in enumerate(ages)]
    for j,e in enumerate(e for e in cold if e not in mask):
        slot = order[(len(hits)+j) % len(order)]
        owners[slot], ages[slot] = e, 0
    return owners, ages


@torch.inference_mode()
def run(args):
    torch.manual_seed(1301)
    library = args.baseline or (HERE / "vmini" / "ops.so")
    torch.ops.load_library(str(library.resolve()))
    gpu = torch.cuda.get_device_properties(0)
    meta = dict(library=str(library.resolve()), binary=sha256(library.read_bytes()).hexdigest(),
                gpu=str(gpu), mode="original" if args.baseline else MODE, cases={})
    gold = json.loads(args.compare.read_text())["cases"] if args.compare else None
    bank = tensors(args.layer)
    scales = [a.clone() for a in bank[1::2]]
    reference = torch.cat([w.cuda().view(128, -1, 196608) for w in bank[::2]], dim=1)
    for name, x, gate, selected, owners, previous, mask_all in cases(args.capture, args.layer):
        m, slots = len(x), len(owners)
        tile = 16 if m < 512 else 32 if m < 2048 else 48
        counts = Counter(e for row in selected for e in row)
        cold = sorted(set(counts) - set(owners))
        assert sum(counts.values()) == m * 8 and len(set(owners)-{-1}) == sum(e >= 0 for e in owners)
        # W13 always split. Two guard units model KV-owned storage.
        units = torch.arange(1, 3*slots + 1, dtype=torch.int32, device="cuda").view(3, slots).T.contiguous()
        state = torch.tensor([owners, [(i*13)%23 for i in range(slots)]], device="cuda", dtype=torch.int32)
        orig = state.clone()
        arena = reference.new_full((slots*3+2, 196608), 0x55443322)
        live = torch.tensor(owners, device="cuda") >= 0
        arena[units[live].long()] = reference[state[0,live].long()]
        base = arena.clone()
        active_mask = set(range(128)) if mask_all else set(range(1,128,2))
        mask = torch.tensor([e in active_mask for e in range(128)], device="cuda")
        def issue(enabled):
            opt = (mask,) if enabled else ()
            return torch.ops.vmini.moe(x, gate, *bank, units, state, arena, False, *opt)
        def reset():
            state.copy_(orig)
            arena.copy_(base)
        def verify(enable):
            bypass = active_mask if enable and MODE == "readthrough" else set()
            predicted = orig.tolist()
            expected = base.clone()
            for j in range(2):
                result = issue(enable)
                predicted = advance(predicted, counts, bypass)
                assert state.tolist() == list(predicted), (name, j, "slot plan")
                keep = state[0] >= 0
                expected[units[keep].long()] = reference[state[0,keep].long()]
                assert torch.equal(expected, arena), (name, j, "resident and guard bytes")
                bits = result.view(torch.int16)
                digest = sha256(bits.cpu().numpy().tobytes()).hexdigest()
                if j == 0:
                    first = bits.clone()
                assert torch.equal(first, bits), (name, "next step")
                if gold:
                    assert digest == gold[name]["sha256"], (name, "V3")
                if previous is not None:
                    assert torch.equal(bits, previous.view(torch.int16)), (name, "captured GPU")
            return digest
        digest = verify(False)
        if not args.baseline:
            reset()
            assert verify(True) == digest
        masked = set(cold) & active_mask if not args.baseline else set()
        bypass = masked if MODE == "readthrough" else set()
        fused = {e for e in masked if counts[e] <= tile} if MODE == "fuse_refill" else set()
        details = dict(sha256=digest, m=m, rows=m*8, slots=slots, active=len(counts),
                       miss=len(cold), miss_routes=sum(counts[e] for e in cold),
                       tile_m=tile, tiles=sum((n+tile-1)//tile for n in counts.values()),
                       cold_tiles=sum((counts[e]+tile-1)//tile for e in cold),
                       refill=len(cold)-len(bypass), fused=len(fused), readthrough=len(bypass))
        # Reset the entire bank outside the timed interval. Interleave both paths.
        modes = [False] if args.baseline else [False, True]
        events = {e: [] for e in modes}
        for rep in range(args.reps + 4):
            for enabled in modes[::(-1 if rep%2 else 1)]:
                reset()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                issue(enabled)
                b.record()
                if rep >= 4:
                    events[enabled].append((a,b))
        torch.cuda.synchronize()
        for enabled, pairs in events.items():
            times = [a.elapsed_time(b)*1000 for a,b in pairs]
            details["candidate" if enabled else "explicit"] = dict(us=times, median_us=statistics.median(times),
                p90_us=statistics.quantiles(times,n=10,method="inclusive")[8])
        meta["cases"][name] = details
        print(name, "PASS", details["miss"], round(details["explicit"]["median_us"],1),
              round(details.get("candidate",{}).get("median_us",0),1), flush=True)
    assert all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a,b in zip(scales,bank[1::2]))
    assert meta["cases"], "no input for selected layer"
    if gold:
        assert set(gold) == set(meta["cases"])
    args.out.write_text(json.dumps(meta,indent=2)+"\n")
    print("PASS", meta["mode"], len(meta["cases"]), "cases; scales bitwise unchanged")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--capture", type=Path)
    ap.add_argument("--layer", type=int, default=23)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=15)
    run(ap.parse_args())
