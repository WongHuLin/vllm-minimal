"""Independent miss planner. It never publishes an owner or submits a transfer."""
from enum import IntEnum
from typing import NamedTuple
import torch


class Path(IntEnum):
    UNUSED = -1
    RESIDENT = 0
    CPU = 1
    READ = 2
    FUSED = 3
    FILL = 4
    DMA = 5


class Prices(NamedTuple):
    """Non-negative integer nanoseconds. Supply measurements from the target host."""
    launch: int
    expert: int
    route: int
    tile: int
    read_per_tile: int
    fused_extra: int
    fill: int
    dma_launch: int
    dma_per_expert: int
    cpu_per_expert: int
    join: int

    def tensor(self, device):
        if any(type(x) is not int or not 0 <= x < 2**31 for x in self):
            raise ValueError("Expected non-negative int32 prices")
        return torch.tensor(self, device=device, dtype=torch.int32)


def plan(ids, kind, prices, cpu_ns, temporary_slots=0):
    """One path per expert, plus three integer diagnostics, all on the GPU.

    ids[m,8] contains logical IDs. kind[128] contains 0 for resident, 1 for
    uncached and 2 for an exclusively claimed refill slot. A temporary slot
    must already be reserved, distinct from live units and other slots.
    cpu_ns[j] covers transfer and task computation for j post-top-k routes.
    A negative cost or missing entry disables that prefix. The CPU bridge
    supports up to 32 input rows and 128 CPU jobs; other shapes stay on GPU.
    """
    return torch.ops.vmini.plan_misses(ids, kind, prices, cpu_ns, temporary_slots)
