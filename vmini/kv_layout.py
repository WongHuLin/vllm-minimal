# SPDX-License-Identifier: Apache-2.0
"""Transpose complete groups within a request, using its existing 768 KiB units."""
import torch
import triton
import triton.language as tl

GROUP = 24
FIRST = 4


@triton.jit
def _transpose(DATA, PAIRS, IDS, G: tl.constexpr, PREV: tl.constexpr, TILE: tl.constexpr):
    # Each pair of off-diagonal cells belongs to exactly one program.
    # DATA is viewed as int32 to preserve all FP16 bit patterns.
    pair = tl.program_id(0)
    i, j = pair // G, pair % G
    if i // PREV >= j // PREV:
        return
    group = tl.program_id(1)
    tile = tl.program_id(2)
    half = tile % 2
    plane = (tile // 2) % 2
    sub = (tile // 4) % (24 // G)
    start = tile // (4 * (24 // G)) * TILE
    ii = tl.load(IDS + group * G + i)
    jj = tl.load(IDS + group * G + (j // PREV) * PREV + i % PREV)
    u = tl.load(PAIRS + ii * 2 + half).to(tl.int64)
    v = tl.load(PAIRS + jj * 2 + half).to(tl.int64)
    offset = (plane * 24 + sub * G) * 4096 + start + tl.arange(0, TILE)
    a = DATA + (u * 48 + j) * 4096 + offset
    b = DATA + (v * 48 + (i // PREV) * PREV + j % PREV) * 4096 + offset
    x = tl.load(a)
    y = tl.load(b)
    tl.store(a, y)
    tl.store(b, x)


def transpose(arena, pairs, ids, group, prev=1):
    tile = 1024
    grid = (group * group, ids.shape[0], 4 * (24 // group) * (4096 // tile))
    _transpose[grid](arena, pairs, ids, group, prev, tile)


def addresses(pairs, layers, ids, group):
    # Within a group swap the page index with the low digit of the layer.
    # One unit stores 24/group runs of group consecutive pages.
    unit = pairs[ids[:, (layers[:, 0] % group)].T, layers // 24]
    lane = torch.arange(group, device=pairs.device, dtype=torch.int32)
    base = unit * 48 + layers % 24 // group * group
    return (base[:, :, None] + lane).flatten(1)


def extend(pairs, layers, old, previous, rows):
    # One complete FA2 tile first, then all six tiles of the 24-page group.
    added = pairs[old.size(1):, layers[:, 0] // 24].T * 48 + layers % 24
    pages = torch.cat((old, added), dim=1)
    pending = []
    prev = 1
    for width in ((FIRST, GROUP) if FIRST else (GROUP,)):
        groups, move = [], []
        for before, after in zip(previous, rows):
            start = len(before) // width * width
            for p in range(start, len(after) - width + 1, width):
                chunk = after[p:p + width]
                if p < len(before):
                    move.append(chunk)
                if width == GROUP or p >= len(after) // GROUP * GROUP:
                    groups.append(chunk)
        if groups:
            ids = torch.tensor(groups, device=pairs.device, dtype=torch.long)
            pages.index_copy_(1, ids.flatten(), addresses(pairs, layers, ids, width))
        if move:
            ids = torch.tensor(move, device=pairs.device, dtype=torch.long)
            pending.append((ids, width, prev))
        prev = width
    return pages, pending
