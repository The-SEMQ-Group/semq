# Copyright (c) 2026 The SEMQ Group Inc.
# Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.

"""The examples encode the rows they are given."""

import importlib.util
from pathlib import Path

import numpy as np
from semq_polar import PolarCodes

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

# A unit float32 row that PolarCodes.encode keeps as supplied. Normalizing it
# again in float64 moves pair 6 from radial bin 3 to bin 4, which changes one
# bit in each of the three radial planes.
ROW = np.frombuffer(
    bytes.fromhex(
        "7575aabd977c8d3c2ee9603e0d6bce3e3d0f8e3de204c3bbbe3be63e307850be"
        "8e31203e746ba4be6c7c6c3ce500a33ee2f881bc07d3b93ec120f8bd6a4ecbbe"
    ),
    dtype="<f4",
)


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_search_encodes_the_supplied_rows():
    x = np.tile(ROW, (3, 1))
    unit, queries, docs = load("search").prepare(x, False)
    expected = PolarCodes.encode(x, space=queries.space)
    assert expected.data[8:] == bytes.fromhex("b5af5d637a708a0b") * 3
    assert queries.data + docs.data[8:] == expected.data
    # The baseline copy is renormalized, and its code differs for this row.
    renormalized = PolarCodes.encode(unit, space=queries.space)
    assert renormalized.data[8:] == bytes.fromhex("b5af5d633a30ca0b") * 3
