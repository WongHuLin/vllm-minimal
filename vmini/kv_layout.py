# SPDX-License-Identifier: Apache-2.0
"""Transpose complete groups within a request, using its existing 768 KiB units."""
import torch
import triton
import triton.language as tl

GROUP = 24


@triton.jit
def _transpose(DATA, PAIRS, IDS, G: tl.constexpr, TILE: tl.constexpr):
    # Each pair of off-diagonal cells belongs to exactly one program.
    # DATA is viewed as int32 to preserve all FP16 bit patterns.
    pair = tl.program_id(0)
    i, j = pair // G, pair % G
    if i >= j:
        return
    group = tl.program_id(1)
    tile = tl.program_id(2)
    half = tile % 2
    plane = (tile // 2) % 2
    sub = (tile // 4) % (24 // G)
    start = tile // (4 * (24 // G)) * TILE
    ii = tl.load(IDS + group * G + i)
    jj = tl.load(IDS + group * G + j)
    u = tl.load(PAIRS + ii * 2 + half).to(tl.int64)
    v = tl.load(PAIRS + jj * 2 + half).to(tl.int64)
    offset = (plane * 24 + sub * G) * 4096 + start + tl.arange(0, TILE)
    a = DATA + (u * 48 + j) * 4096 + offset
    b = DATA + (v * 48 + i) * 4096 + offset
    x = tl.load(a)
    y = tl.load(b)
    tl.store(a, y)
    tl.store(b, x)


def transpose(arena, pairs, ids, group):
    tile = 1024
    grid = (group * group, ids.shape[0], 4 * (24 // group) * (4096 // tile))
    _transpose[grid](arena, pairs, ids, group, tile)


def addresses(pairs, layers, ids, group):
    # Within a group swap the page index with the low digit of the layer.
    # One unit stores 24/group runs of group consecutive pages.
    unit = pairs[ids[:, (layers[:, 0] % group)].T, layers // 24]
    lane = torch.arange(group, device=pairs.device, dtype=torch.int32)
    base = unit * 48 + layers % 24 // group * group
    return (base[:, :, None] + lane).flatten(1)


def extend(pairs, layers, old, previous, rows):
    groups, move = [], []
    for before, after in zip(previous, rows):
        start = len(before) // GROUP * GROUP
        for p in range(start, len(after) - GROUP + 1, GROUP):
            group = after[p:p + GROUP]
            groups.append(group)
            if p < len(before):
                move.append(group)
    # Incomplete groups remain page-major until all their units are owned.
    added = pairs[old.size(1):, layers[:, 0] // 24].T * 48 + layers % 24
    pages = torch.cat((old, added), dim=1)
    if groups:
        ids = torch.tensor(groups, device=pairs.device, dtype=torch.long)
        pages.index_copy_(1, ids.flatten(), addresses(pairs, layers, ids, GROUP))
    pending = torch.tensor(move, device=pairs.device, dtype=torch.long) if move else None
    return pages, pending
