# SPDX-License-Identifier: Apache-2.0
"""CPU expert packing, worker lifetime and hybrid MoE counters."""
import ctypes as C
import os
from contextlib import contextmanager
from pathlib import Path

import torch


def new_counters(device):
    return torch.zeros(14, device=device, dtype=torch.int32)


def read_counters(counts):
    """Decode hybrid_moe's native layout and preserve the public stats order."""
    (routes, experts, eligible, split, bypass, misses, active, single, multi,
     repeated, repeated_rows, peak, dynamic, cpu_refills) = counts.tolist()
    # An expert refilled while the CPU computes it is already a CPU miss.
    return dict(activations=active, misses=misses, hits=active - misses,
                dma_refills=misses - experts - bypass, cpu_refills=cpu_refills, read_only=bypass,
                read_only_single_tile=single, read_only_multi_tile=multi,
                cpu_experts=experts, cpu_routes=routes, cpu_peak_routes=peak,
                cpu_multi_experts=repeated, cpu_multi_routes=repeated_rows,
                cpu_eligible_calls=eligible, cpu_split_calls=split, dynamic_calls=dynamic)


def _numbers(path):
    cpus = set()
    for item in path.read_text().strip().split(","):
        ends = item.split("-")
        cpus.update(range(int(ends[0]), int(ends[-1]) + 1))
    return cpus


def cpu_team(device, first):
    """Find 32 consecutive physical cores without escaping the caller's cpuset."""
    if first is None:
        return None
    if first != "auto" and (type(first) is not int or not 0 <= first <= 992):
        raise ValueError("cpu_first must be 'auto', None or an integer in [0, 992]")
    try:
        flags = set(Path("/proc/cpuinfo").read_text().split("flags", 1)[1].splitlines()[0].split())
        required = {"avx512_fp16", "avx512vbmi", "avx512bw", "avx512vl", "avx512dq"}
        if required <= flags:
            allowed = os.sched_getaffinity(0)
            prop = torch.cuda.get_device_properties(device)
            pci = f"{prop.pci_domain_id:04x}:{prop.pci_bus_id:02x}:{prop.pci_device_id:02x}.0"
            local = _numbers(Path("/sys/bus/pci/devices") / pci / "local_cpulist")
            if first == "auto":
                allowed = allowed & local
            for start in sorted(allowed) if first == "auto" else [first]:
                cores = range(start, start + 32)
                if start > 992 or not set(cores).issubset(allowed):
                    continue
                topology = [Path(f"/sys/devices/system/cpu/cpu{i}/topology") for i in cores]
                if len({(p / "physical_package_id").read_text() for p in topology}) != 1:
                    continue
                siblings = [_numbers(p / "thread_siblings_list") for p in topology]
                if len({min(s) for s in siblings}) != 32:
                    continue
                offsets = {max(s) - i for i, s in zip(cores, siblings)}
                offset = offsets.pop() if len(offsets) == 1 else 0
                if offset < 32 or not all(i + offset in allowed and i + offset < 1024 for i in cores):
                    offset = 0
                return start, offset
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    if first != "auto":
        raise RuntimeError("CPU experts require AVX-512 FP16 and 32 allowed physical cores on one socket")
    return None


@contextmanager
def workers(device, team):
    """The caller is the last worker. Release spinning threads even on failure."""
    if team is None:
        yield
        return
    first, sibling = team
    allowed = os.sched_getaffinity(0)
    cores = set(range(first, first + 32))
    if not (cores | {i + sibling for i in cores}) <= allowed:
        raise RuntimeError("CPU affinity changed after loading the model")
    anchor = torch.empty(0, device=device)
    try:
        os.sched_setaffinity(0, {first + 31})
        torch.ops.vmini.cpu_open(anchor, first, sibling)
        try:
            yield
        finally:
            torch.ops.vmini.cpu_close(anchor)
    finally:
        os.sched_setaffinity(0, allowed)


@contextmanager
def refill_scope(state):
    """Join background weight copies before returning the pool to the caller."""
    torch.ops.vmini.refill_scope(state, True)
    try:
        yield
    finally:
        torch.ops.vmini.refill_scope(state, False)


def pack_experts(get, layer):
    """Build the CPU layout from the GPTQ tensors validated by weights.pack."""
    lib = C.CDLL(str(Path(__file__).with_name("cpu.so")))
    lib.ht_bytes.restype = C.c_size_t
    lib.ht_pack.argtypes = [C.c_void_p] * 7
    result = torch.empty((128, lib.ht_bytes()), dtype=torch.uint8, device="cpu")
    for e, dest in enumerate(result):
        prefix = f"model.layers.{layer}.mlp.experts.{e}."
        args = [get(prefix + proj + "_proj." + suffix).contiguous()
                for proj in ("gate", "up", "down") for suffix in ("qweight", "scales")]
        if lib.ht_pack(dest.data_ptr(), *(a.data_ptr() for a in args)):
            raise RuntimeError("Failed to pack CPU weights")
    return result
