# Copyright (c) 2026 The SEMQ Group Inc.
# Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.

"""Immutable POL1 blocks with an explicit encoder-space identity."""

from dataclasses import dataclass, field
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native

__all__ = ["PolarCodes"]


@dataclass(frozen=True, slots=True)
class PolarCodes:
    """A POL1 descriptor and packed rows in a single encoder space.

    The caller assigns a stable space identifier covering encoder revision,
    preprocessing and normalization. Keep it alongside the bytes when persisting
    the block. A POL1 descriptor stores the dimension only.
    """

    data: bytes = field(repr=False)
    space: str = field(kw_only=True)
    dimension: int = field(init=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.space, str)
            or not self.space.strip()
            or "\0" in self.space
        ):
            raise ValueError("space must be a non-empty encoder identifier")
        object.__setattr__(self, "dimension", _native.dimension(self.data))

    def __len__(self) -> int:
        return (len(self.data) - 8) // (self.dimension // 2)

    @classmethod
    def encode(cls, vectors: ArrayLike, *, space: str) -> Self:
        """Encode nonzero rows as directions.

        Preserve float32 rows already unit to within four float32 epsilons,
        avoiding a second rounding at cell boundaries. Normalize other rows
        in float64 after scaling by their largest absolute entry.
        """
        x = np.asarray(vectors)
        if x.ndim != 2 or x.dtype.kind not in "iuf":
            raise ValueError("vectors must be a two-dimensional real numeric array")
        d = x.shape[1]
        if d < 16 or d > 65536 or d % 16:
            raise ValueError("POL1 requires a dimension divisible by 16 in [16, 65536]")
        rows = x.astype(np.float64, order="C")
        maxima = np.max(np.abs(rows), axis=1)
        if not np.all(np.isfinite(maxima) & (maxima > 0)):
            raise ValueError("vectors must contain finite nonzero rows")
        rows /= maxima[:, None]
        norms = np.linalg.norm(rows, axis=1)
        rows /= norms[:, None]
        if x.dtype.kind == "f" and x.itemsize == 4:
            keep = np.abs(maxima * norms - 1) <= 4 * np.finfo(np.float32).eps
            np.copyto(rows, x, where=keep[:, None])
        return cls(_native.encode(rows.astype(np.float32).tobytes(), d), space=space)

    def decode(self, *, unit: bool = True) -> NDArray[np.float32] | NDArray[np.float64]:
        """Return a read-only matrix of unit float32 rows or raw float64 centers."""
        raw = _native.decode(self.data, unit)
        return np.frombuffer(raw, dtype=np.float32 if unit else np.float64).reshape(
            len(self), self.dimension
        )

    def score(self, documents: "PolarCodes") -> NDArray[np.float64]:
        """Score these queries against packed documents in the same space.

        Returns one row per query and one column per document in input order.
        Use document slices in separate blocks to bound output memory.
        """
        if self.dimension != documents.dimension or self.space != documents.space:
            raise ValueError("queries and documents must share a dimension and space")
        scores = np.empty((len(self), len(documents)), dtype=np.float64)
        _native.score(self.data, documents.data, scores)
        return scores
