# SPDX-License-Identifier: Apache-2.0
"""SM86 FP16 bit tests for the causal verification tile. No model required."""
from itertools import accumulate
from pathlib import Path

import torch


def inputs(widths, ends):
    assert len(ends) == len(widths) and all(e >= w for e, w in zip(ends, widths))
    spans = [(e + 15) // 16 for e in ends]
    units = (sum(spans) + 23) // 24
    # Distinct nonconsecutive 16 KiB K pages. Each unit has 24 K and 24 V.
    ids = iter(torch.randperm(units * 24).tolist())
    table, writes = [], []
    for w, e, n in zip(widths, ends, spans):
        blocks = [next(ids) for _ in range(n)]
        row = [48 * (b // 24) + b % 24 for b in blocks]
        writes.extend(row[t // 16] * 16 + t % 16 for t in range(e - w, e))
        table.append(row + [0] * (max(spans) - n))

    def fp16(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float16)

    def i32(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    q = fp16(sum(widths), 32, 128)
    k = fp16(sum(widths), 4, 128)
    v = fp16(sum(widths), 40, 128)[:, -4:]  # strided projection view
    kv = fp16(units, 2, 24, 16, 4, 128)
    return (q, k, v, kv, torch.tensor(writes, device="cuda"),
            i32(list(accumulate(widths, initial=0))), i32(ends), i32(table), max(widths))


def check():
    torch.ops.load_library(str(Path(__file__).with_name("vmini") / "ops.so"))
    torch.manual_seed(831)
    attention = torch.ops.vmini.attention
    for batch in range(1, 33):
        widths = [1 + (batch + j) % 8 for j in range(batch)]
        ends = [(16, 17, 63, 64, 65, 128, 129, 1025)[i % 8] for i in range(batch)]
        args = inputs(widths, ends)
        ref = attention(*args)
        packed = attention(*args, True)
        assert torch.equal(ref.view(torch.int16), packed.view(torch.int16)), batch

    for widths, ends in (([1], [1]), ([8], [8]), ([1, 2, 5, 8], [31584] * 4),
                         ([5] * 32, [8192] * 32), ([9, 1], [65, 16]), ([2] * 33, [65] * 33)):
        args = inputs(widths, ends)
        ref = attention(*args)
        packed = attention(*args, True)
        assert torch.equal(ref.view(torch.int16), packed.view(torch.int16)), widths

    # The last KV of each request must not affect earlier queries in the same tile.
    widths = list(range(1, 9))
    args = inputs(widths, list(range(64, 72)))
    last = args[5][1:].long() - 1
    a = attention(*args, True)
    args[2][last] += 100
    b = attention(*args, True)
    different = (a.view(torch.int16) != b.view(torch.int16)).any((1, 2))
    assert torch.equal(different.nonzero().flatten(), last)
    print("PASS ragged GQA, 1–32 requests, q=1..8, q=9 fallback, causal isolation")


if __name__ == "__main__":
    check()
