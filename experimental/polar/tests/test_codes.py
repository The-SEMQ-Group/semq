# Copyright (c) 2026 The SEMQ Group Inc.
# Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.

"""POL1 interoperability, shape checks and normalization."""

import hashlib
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from semq_polar import PolarCodes, _native

HEADER = b"POL1\x10\x00\x00\x00"
SPACE = "encoder@3|query|192"


def test_frozen_reference():
    # Known input to polar_encode from test_polar.c. It is intentionally not unit.
    raw = (
        np.array(
            [-2, -6, -6, -5, 6, -5, 3, 6, 2, 6, -3, -2, -5, 5, 18, -18], np.float32
        )
        / 32
    )
    block = HEADER + bytes.fromhex("33ddc45891ce8045")
    assert _native.encode(raw.tobytes(), 16) == block
    codes = PolarCodes(block, space=SPACE)
    unit = codes.decode()
    assert unit.dtype == np.float32
    assert unit.shape == (1, 16)
    assert hashlib.sha256(unit.astype("<f4").tobytes()).hexdigest() == (
        "5db05c8adb042c7ea837c0f3bd83ab0380a57c944f35bdeb7bb817e772757cc4"
    )
    assert not unit.flags.writeable
    np.testing.assert_allclose(np.linalg.norm(codes.decode()), 1, atol=1e-7)


@pytest.mark.parametrize("d", [16, 384, 768, 65536])
def test_batch(d):
    rows = np.random.default_rng(17).normal(size=(3, d)).astype(np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    before = rows.copy()
    codes = PolarCodes.encode(rows, space=SPACE)
    np.testing.assert_array_equal(rows, before)
    assert len(codes) == len(rows)
    assert codes.dimension == d
    assert codes.data == _native.encode(rows.tobytes(), d)
    assert len(codes.data) == 8 + len(rows) * d // 2
    assert codes.data[:8] == b"POL1" + d.to_bytes(4, "little")
    assert codes == PolarCodes(codes.data, space=SPACE)
    assert codes != PolarCodes(codes.data, space="other")
    with pytest.raises(FrozenInstanceError):
        codes.space = "changed"  # type: ignore[misc]
    reversed_rows = PolarCodes.encode(rows[::-1], space=SPACE)
    np.testing.assert_array_equal(codes.decode()[::-1], reversed_rows.decode())
    np.testing.assert_allclose(np.linalg.norm(codes.decode(), axis=1), 1, atol=1e-7)


def test_extreme_finite_scales():
    tiny = np.nextafter(0.0, 1.0)
    huge = np.finfo(np.float64).max
    values = np.full((2, 16), [[tiny], [huge]])
    assert PolarCodes.encode(values, space=SPACE) == PolarCodes.encode(
        np.ones((2, 16), dtype=np.int64), space=SPACE
    )


def test_empty_block():
    codes = PolarCodes.encode(np.empty((0, 16)), space=SPACE)
    assert len(codes) == 0
    assert codes.data == HEADER
    assert codes.decode().shape == (0, 16)


@pytest.mark.parametrize(
    "data", [b"", HEADER[:7], HEADER + b"!", b"PHAS" + HEADER[4:], b"POL1" + bytes(4)]
)
def test_invalid_blocks(data):
    with pytest.raises(ValueError):
        PolarCodes(data, space=SPACE)
    with pytest.raises(ValueError):
        _native.decode(data, True)


@pytest.mark.parametrize("space", [None, "", " \t", "x\x00", 123])
def test_invalid_space(space):
    with pytest.raises(ValueError, match="space"):
        PolarCodes(HEADER, space=space)


@pytest.mark.parametrize(
    "bad",
    [
        np.ones(16),
        np.zeros((1, 16)),
        np.ones((2, 24)),
        np.ones((1, 1, 16)),
        np.ones((1, 16), bool),
        np.ones((1, 16), complex),
        np.full((1, 16), "3.0"),
        np.full((1, 16), np.nan),
        np.full((1, 16), np.inf),
    ],
)
def test_invalid_vectors(bad):
    with pytest.raises(ValueError):
        PolarCodes.encode(bad, space=SPACE)


def test_reject_mutable_input():
    with pytest.raises(TypeError):
        PolarCodes(bytearray(HEADER), space=SPACE)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0, -16, 24, 65552, 2**64 + 16])
def test_native_dimension_bounds(bad):
    with pytest.raises((ValueError, OverflowError)):
        _native.encode(b"", bad)


def test_native_truncated_and_nonfinite():
    with pytest.raises(ValueError):
        _native.encode(bytes(63), 16)
    with pytest.raises(ValueError):
        _native.encode(np.full((2, 16), np.nan, dtype=np.float32).tobytes(), 16)


@pytest.mark.parametrize("nq,nr", [(0, 0), (0, 7), (2, 0), (1, 1), (33, 65)])
def test_scores_match_reference_and_tiling(nq, nr):
    x = np.random.default_rng(79).standard_normal((nq + nr, 384))
    queries = PolarCodes.encode(x[:nq], space=SPACE)
    documents = PolarCodes.encode(x[nq:], space=SPACE)
    scores = queries.score(documents)
    assert scores.shape == (nq, nr)
    assert scores.dtype == np.float64

    # Follow the profile's two different rounding paths and sequential sums.
    q = queries.decode().astype(np.float64)
    raw = documents.decode(unit=False)
    assert raw.dtype == np.float64
    d = raw.astype(np.float32).astype(np.float64)
    dot = np.zeros_like(scores)
    norm = np.zeros(nr)
    for i in range(d.shape[1]):
        dot += q[:, i, None] * d[None, :, i]
        norm += d[:, i] ** 2
    np.testing.assert_array_equal(scores, dot / np.sqrt(norm))
    for i in range(nq):
        one = PolarCodes.encode(x[i : i + 1], space=SPACE)
        np.testing.assert_array_equal(scores[i], one.score(documents)[0])


def test_score_rejects_incompatible_blocks():
    docs = PolarCodes.encode(np.ones((1, 16)), space=SPACE)
    other = PolarCodes(docs.data, space="different model")
    larger = PolarCodes.encode(np.ones((1, 32)), space=SPACE)
    for queries in (other, larger):
        with pytest.raises(ValueError, match="space"):
            queries.score(docs)
    with pytest.raises(ValueError):
        _native.score(docs.data, larger.data, np.empty((1, 1)))
    with pytest.raises(ValueError):
        _native.score(docs.data[:-1], docs.data, np.empty((1, 1)))


def test_score_rejects_wrong_output_buffer():
    docs = PolarCodes.encode(np.ones((2, 16)), space=SPACE)
    for out in (np.zeros(3), np.zeros(4, dtype=np.int64), np.zeros(8)[::2]):
        with pytest.raises((BufferError, ValueError)):
            _native.score(docs.data, docs.data, out)
        assert not out.any()


def test_storing_a_block_preserves_self_search(tmp_path):
    x = np.eye(16, dtype=np.float32)
    codes = PolarCodes.encode(x, space=SPACE)
    path = tmp_path / "basis.pol1"
    path.write_bytes(codes.data)
    restored = PolarCodes(path.read_bytes(), space=SPACE)
    np.testing.assert_array_equal(restored.score(restored).argmax(1), np.arange(16))
