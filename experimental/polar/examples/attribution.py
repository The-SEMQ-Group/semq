# Copyright (c) 2026 The SEMQ Group Inc.
# Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.

"""A small controlled experiment with a global rating and a separate attribute."""

import numpy as np
from semq_polar import PolarCodes


def centers(codes):
    """Unit directions in the plane basis, using only POL1 representatives."""
    x = codes.decode(unit=False)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def rating_basis(codes, ratings):
    """Fit four rating contrasts and a ridge direction on training rows only."""
    ratings = np.asarray(ratings)
    if ratings.shape != (len(codes),) or set(ratings) != {1, 2, 3, 4, 5}:
        raise ValueError("supply one rating per row and include all five levels")
    x = centers(codes)
    means = np.stack([x[ratings == k].mean(axis=0) for k in range(1, 6)])
    contrasts = (means - means[2])[[0, 1, 3, 4]]

    # Equal total weight for each side of the high / low rating comparison.
    keep = ratings != 3
    y = np.where(ratings[keep] > 3, 1.0, -1.0)
    w = np.where(y > 0, 0.5 / (y > 0).sum(), 0.5 / (y < 0).sum())
    z = x[keep]
    z -= w @ z
    scale_sq = w @ (z * z).sum(axis=1) / np.sqrt(codes.dimension)
    a = np.sqrt(w)[:, None] * z
    b = np.sqrt(w) * y
    # Solve in the smaller space. The scalar scale does not affect orientation.
    ridge = 0.01 * scale_sq
    if ridge == 0:
        raise ValueError("rating examples have no variation")
    if len(a) < codes.dimension:
        axis = a.T @ np.linalg.solve(a @ a.T + ridge * np.eye(len(a)), b)
    else:
        axis = np.linalg.solve(a.T @ a + ridge * np.eye(codes.dimension), a.T @ b)
    norm = np.linalg.norm(axis)
    directions = contrasts.T
    if norm > 1e-12:
        directions = np.column_stack((axis / norm, directions))
    u, s, _ = np.linalg.svd(directions, full_matrices=False)
    return u[:, s > 1e-10]


def residual(codes, basis):
    """Remove the fitted components without changing the stored block."""
    x = centers(codes)
    return x - (x @ basis) @ basis.T


def held_out_r2(train, ratings, test, held_out):
    """Fit a fresh least-squares rating reader and score it on held-out rows.

    One means the reader recovers the held-out ratings. Zero means it does no
    better than the mean training rating.
    """
    center, mean = train.mean(axis=0), ratings.mean()
    weights, *_ = np.linalg.lstsq(train - center, ratings - mean, rcond=None)
    error = held_out - mean - (test - center) @ weights
    spread = held_out - mean
    return 1 - (error @ error) / (spread @ spread)


def demo():
    # Synthetic input with a known independent attribute and no downloaded data.
    rng = np.random.default_rng(73)
    space = "toy-ratings@1"

    def draw(n):
        labels = np.repeat(np.arange(1, 6), 2 * n)
        attribute = np.tile([-1, 1], 5 * n)
        x = rng.normal(scale=0.06, size=(len(labels), 64))
        x[:, 0] += (labels - 3) / 2
        x[:, 8] += attribute
        return PolarCodes.encode(x, space=space), labels, attribute

    train, ratings, signs = draw(30)
    test, held_out, expected = draw(10)
    basis = rating_basis(train, ratings)
    z = residual(train, basis)
    z_test = residual(test, basis)
    means = np.stack([z[ratings == k].mean(axis=0) for k in range(1, 6)])
    np.testing.assert_allclose(means - means[2], 0.0, atol=1e-10)
    # Each reader is fitted on training rows only and scored on the test rows.
    before = held_out_r2(centers(train), ratings, centers(test), held_out)
    after = held_out_r2(z, ratings, z_test, held_out)
    direction = z[signs == 1].mean(axis=0) - z[signs == -1].mean(axis=0)
    predictions = np.sign(z_test @ direction)
    print(f"Removed directions   {basis.shape[1]}")
    print(f"Held-out rating R^2, linear reader   before {before:z.2f}   after {after:z.2f}")
    print(f"Synthetic attribute accuracy   {(predictions == expected).mean():.1%}")


if __name__ == "__main__":
    demo()
