# Copyright (c) 2026 The SEMQ Group Inc.
# Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.

"""An independent POL1 encoder written from the README, compared with the kernel.

It shares no code with polar.c: it sorts every refinement candidate instead of
counting bins, and it rounds the fused steps through exact rationals. A bug in
the allocation that the C encoder and decoder share would still fail here.
"""

import math
from bisect import bisect_right
from fractions import Fraction

import numpy as np
import pytest
from semq_polar import _native

# polar_cuts and polar_subcuts from tables.h.
CUTS = [
    float.fromhex(v)
    for v in (
        "0x1.69689be6900b8p-2",
        "0x1.2ab32f620b43dp-1",
        "0x1.9af385821ee93p-1",
        "0x1.070bd833450b8p+0",
        "0x1.45d518de8e204p+0",
        "0x1.8fb8ab8a979a8p+0",
        "0x1.f38aa2157c238p+0",
    )
]
SUBCUTS = [
    float.fromhex(v)
    for v in (
        "0x1.bb47da5ad9304p-3",
        "0x1.e2399bccea2a4p-2",
        "0x1.62e5356b64a1cp-1",
        "0x1.d3bae70198509p-1",
        "0x1.2585611eb815ep+0",
        "0x1.68e17a61a8a5cp+0",
        "0x1.bcd38fe01452cp+0",
        "0x1.24b921b703c51p+1",
    )
]
# Rank by base radial bin for A5, A6 and R4, in wire order. Lower wins.
RANKS = (
    (22, 18, 12, 7, 4, 3, 2, 0),
    (23, 21, 20, 19, 15, 11, 8, 5),
    (10, 14, 17, 16, 13, 9, 6, 1),
)
PI = float.fromhex("0x1.921fb54442d18p+1")
C1 = float.fromhex("0x1.fd51f9ab0ca38p-1")
C3 = float.fromhex("-0x1.2448dcfa446afp-2")
C5 = float.fromhex("0x1.379150b2c31bcp-4")


def fma(a, b, c):
    """a * b + c with one rounding. Converting a Fraction rounds correctly."""
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def sector(x, y):
    ax, ay = abs(x), abs(y)
    theta = 0.0
    if ax or ay:
        t = min(ax, ay) / max(ax, ay)
        t2 = t * t
        theta = t * fma(fma(C5, t2, C3), t2, C1)
        if ay > ax:
            theta = PI / 2 - theta
        if x < 0:
            theta = PI - theta
        if y < 0:
            theta = -theta
    return min(63, max(0, math.floor((theta + PI) * (64 / (2 * PI)))))


def encode(row):
    """One POL1 row from binary32 values, following the README step by step."""
    m = len(row) // 2
    scale = math.sqrt(m)
    bases, candidates = [], []
    for i, (x, y) in enumerate(row.reshape(m, 2).tolist()):
        r = math.sqrt(x * x + y * y) * scale
        b = bisect_right(CUTS, r)
        q = sector(x, y)
        bases.append((q >> 2) | (b << 4))
        offered = ((q >> 1) & 1, q & 1, int(r >= SUBCUTS[b]))
        candidates += [(RANKS[kind][b], kind, i, offered[kind]) for kind in range(3)]
    bits = [(base >> k) & 1 for k in range(7) for base in bases]
    selected = sorted(candidates)[:m]
    bits += [bit for _, _, bit in sorted(c[1:] for c in selected)]
    return np.packbits(bits, bitorder="little").tobytes()


def rows(d, count):
    """Seeded unit rows, then the same rows with cases the kernels special-case."""
    rng = np.random.default_rng(79 + d)
    for i in range(count):
        x = rng.standard_normal(d).astype(np.float32)
        x /= np.linalg.norm(x)
        if i % 4 == 1:
            # A zero coordinate puts pairs on an axis, exactly between sectors.
            x[::5] = 0
        elif i % 4 == 2:
            # Both zeros, the smallest subnormals and values near the largest.
            x[:6] = [0.0, -0.0, -1e-45, 1e-45, -3e38, 3e38]
        elif i % 4 == 3:
            # Seven pairs repeated: every rank ties across the eight-pair blocks.
            x = np.resize(x[:14], d)
        yield x


def test_worked_example():
    row = np.array(
        [-2, -6, -6, -5, 6, -5, 3, 6, 2, 6, -3, -2, -5, 5, 18, -18], np.float32
    )
    assert encode(row / 32) == bytes.fromhex("33ddc45891ce8045")


@pytest.mark.parametrize(
    "d", [16, 32, 48, 64, 112, 128, 240, 256, 272, 384, 512, 768, 1024, 1536, 3072]
)
def test_kernel_matches_reference(d):
    for i, x in enumerate(rows(d, 16)):
        assert _native.encode(x.tobytes(), d)[8:] == encode(x), (d, i)


def test_kernel_matches_reference_at_the_largest_dimension():
    for i, x in enumerate(rows(65536, 4)):
        assert _native.encode(x.tobytes(), 65536)[8:] == encode(x), i


def test_reference_rows_cover_every_bin_and_refinement_width():
    """The seeded rows reach all eight bins and all five angle + radius widths."""
    bins, widths = set(), set()
    for x in rows(384, 16):
        m = len(x) // 2
        code = np.unpackbits(
            np.frombuffer(encode(x), np.uint8), bitorder="little"
        ).reshape(8, m)
        b = code[4] | (code[5] << 1) | (code[6] << 2)
        bins |= set(b.tolist())
        # Recount which candidates won, from the bins alone, as a decoder would.
        ranked = sorted(
            (RANKS[kind][bin_], kind, i)
            for i, bin_ in enumerate(b.tolist())
            for kind in range(3)
        )[:m]
        won = np.zeros((3, m), int)
        for _, kind, i in ranked:
            won[kind, i] = 1
        angle, radius = (4 + won[0] + won[1]).tolist(), (3 + won[2]).tolist()
        widths |= set(zip(angle, radius, strict=True))
    assert bins == set(range(8))
    assert widths == {(4, 3), (4, 4), (5, 3), (5, 4), (6, 4)}
