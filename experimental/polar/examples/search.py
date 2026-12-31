# Copyright (c) 2026 The SEMQ Group Inc.
# Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.

"""Compare nearest neighbors before and after POL1 encoding, entirely offline."""

import argparse
from pathlib import Path

import numpy as np
from semq_polar import PolarCodes


def wide(x):
    """Optional research preprocessing, shared by queries and documents.

    Mix signed, permuted coordinates in the widest power-of-two blocks that
    divide the dimension. This transform is separate from the POL1 profile.
    """
    d = x.shape[1]
    width = d & -d
    rng = np.random.Generator(np.random.PCG64(729109 + d))
    order = rng.permutation(d)
    signs = rng.choice([-1.0, 1.0], size=d)
    z = np.ascontiguousarray(x[:, order] * signs)
    for power in range(width.bit_length() - 1):
        halves = z.reshape(-1, 2, 1 << power)
        left = halves[:, 0, :].copy()
        halves[:, 0, :] = left + halves[:, 1, :]
        halves[:, 1, :] = left - halves[:, 1, :]
    return (z / np.sqrt(width)).astype(np.float32)


def prepare(x, use_wide):
    """Return unit float32 rows for the baseline, then POL1 queries and documents.

    Direct encoding passes the caller's rows to PolarCodes.encode, which keeps
    float32 rows that are already unit. Normalizing them again here would move
    some values by one float32 step and could change their codes.
    """
    if x.ndim != 2 or x.dtype.kind not in "fiu" or len(x) < 3:
        raise ValueError("expected at least three rows of real embeddings")
    d = x.shape[1]
    if d < 16 or d > 65536 or d % 16:
        raise ValueError("expected a POL1 dimension")
    scaled = x.astype(np.float64)
    scale = np.max(np.abs(scaled), axis=1, keepdims=True)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("expected finite, nonzero rows")
    scaled /= scale
    unit = (scaled / np.linalg.norm(scaled, axis=1, keepdims=True)).astype(np.float32)
    n = min(8, max(1, len(x) // 5))
    rows = wide(unit) if use_wide else x
    space = "example@1/wide" if use_wide else "example@1/direct"
    queries = PolarCodes.encode(rows[:n], space=space)
    docs = PolarCodes.encode(rows[n:], space=space)
    return unit, queries, docs


def compare(x, use_wide):
    unit, queries, docs = prepare(x, use_wide)
    n, d, space = len(queries), queries.dimension, queries.space
    baseline = unit[:n] @ unit[n:].T
    packed = queries.score(docs)
    k = min(10, max(1, len(docs) // 2))
    original = np.argsort(-baseline, axis=1, kind="stable")[:, :k]
    result = np.argsort(-packed, axis=1, kind="stable")[:, :k]
    hits = [len(set(a) & set(b)) for a, b in zip(original, result, strict=True)]
    print(f"{n} queries, {len(docs)} documents, {d} dimensions, {space}")
    print(f"Document bytes   float32 {unit[n:].nbytes}   POL1 {len(docs.data)}")
    print(f"Mean top-{k} overlap   {np.mean(hits) / k:.1%}")
    print("First query, original input row numbers")
    print("float32", original[0] + n)
    print("POL1   ", result[0] + n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vectors", nargs="?", type=Path, help="real N x d .npy matrix")
    parser.add_argument("--wide", action="store_true", help="mix before encoding")
    args = parser.parse_args()
    matrix = (
        np.load(args.vectors, allow_pickle=False)
        if args.vectors
        else np.random.default_rng(17).normal(size=(520, 384))
    )
    compare(matrix, args.wide)
