# SEMQ POLAR

POLAR is an experimental embedding codec. It spends **four bits per real
coordinate** on the angle and local radius of each pair of coordinates.
Every pair gets seven base bits. A shared pool of one extra bit per pair
lets some pairs refine their angle, radius or both. The decoder recovers
that allocation from the row itself. Adding or removing a document leaves
the other rows unchanged.

Use this directory to measure which neighbors survive compression, score
batches directly from codes, and experiment with the geometry of the
decoded centers. POLAR lives outside the installed SDK and its C ABI.
A `POL1` block has its own [binary contract](#binary-contract). Keep it
separate from PHASE rows and [version 2 SDK files](../../docs/reference/file-format.md).

## Start in Python

From the root of a full checkout of this branch, use CPython 3.11 or later
with development headers, CMake 3.20+ and a C11 compiler. Activate a virtual
environment, then run the following commands. The package builds the local
C library and uses NumPy at runtime. The build needs the PHASE polynomial
from this checkout. No separate SDK installation, credentials or models are
required.

```sh
python -m pip install ./experimental/polar
python experimental/polar/examples/search.py
python experimental/polar/examples/attribution.py
```

The first [example](examples/search.py) holds out up to eight queries
from a matrix, ranks the remaining rows before and after encoding, and
prints storage and neighbor overlap. By default it uses synthetic inputs.
To try your own embeddings, supply a real two-dimensional NumPy file with
at least three rows. Use one encoder and preprocessing pipeline per file.

```sh
python experimental/polar/examples/search.py vectors.npy
python experimental/polar/examples/search.py vectors.npy --wide
```

The optional `--wide` preprocessing used in the research runs applies a
seeded permutation, signs and a normalized Walsh-Hadamard transform in
power-of-two blocks. It redistributes energy before encoding. Use the same
transform for queries and documents and record the choice in the space ID.
The descriptor contains only the profile and dimension. Decoding returns
coordinates in the basis you encoded. The default example preserves the
input basis.

### Encode, store and score

```python
from pathlib import Path

import numpy as np
from semq_polar import PolarCodes

space = "example-encoder@1/direct"
vectors = np.eye(16, dtype=np.float32)
docs = PolarCodes.encode(vectors, space=space)
queries = PolarCodes.encode(vectors[[3, 8]], space=space)
assert len(docs.data) == 8 + 16 * 8  # descriptor and sixteen rows

path = Path("example.pol1")
path.write_bytes(docs.data)
restored = PolarCodes(path.read_bytes(), space=space)
scores = queries.score(restored)
assert scores.shape == (2, 16)
assert scores.argmax(axis=1).tolist() == [3, 8]
```

- `PolarCodes.encode` accepts a matrix of finite, nonzero, real vectors.
  A dimension must be a multiple of 16 between 16 and 65,536. The Python
  wrapper normalizes in float64 before casting to float32. It preserves
  float32 rows already within four float32 epsilons of unit length.
  The C entry point consumes float32 directly. To compare exact bytes
  across languages, supply the same normalized float32 input.
- `codes.data` holds the immutable descriptor and all packed rows. Store
  your space ID alongside the block, including the model revision, input
  preparation and basis. The application is responsible for associating
  the correct ID with saved bytes.
- `queries.score(docs)` checks dimension and space and returns a float64
  matrix in input order. Both inputs stay compressed. The result uses
  eight bytes per query-document pair. Split large inputs into blocks to
  limit memory. See the [rounding contract](#scoring-compressed-rows).
- `codes.decode()` returns a read-only float32 matrix of unit vectors.
  `codes.decode(unit=False)` returns the raw float64 representatives.
  Preserve the original bytes if you need to reuse a code exactly.

### Explore rating and attribute information

The [attribution example](examples/attribution.py) fits a subspace using
five rating levels. It combines four contrasts against the middle rating
with a linear estimate of high versus low ratings. For an orthonormal basis
`U`, the residual of a row `x` is `x - (x @ U) @ U.T`. The example applies
this projection to a separate test set and checks whether a second
attribute remains readable. It also fits a least-squares rating reader on
the training rows before and after the projection and prints each reader's
R² on the held-out ratings. It operates on normalized POL1 centers, leaving
the stored blocks unchanged.

The synthetic example demonstrates the calculation. On real data, split by
source before fitting, use the same encoder space throughout and compare
with an unprojected linear reader. Test a second reader on the residuals
to check whether the removed property remains predictable. Equal training
means leave a least-squares reader nothing to fit, so its held-out R² near
zero shows only that the linear signal is gone. Matching the training means
still allows other differences, including correlations.
This projection provides no guarantee of information removal or privacy.

### Compare retrieval with float32 and QUANT

The opt-in [benchmark](examples/benchmark.py) runs the SDK's frozen SciFact
and FiQA inputs through float32, four-bit QUANT (`Codec.quant(d, 8)`) and
POL1. It needs the SDK installed from this checkout and about 374 MiB of
inputs, which it verifies against their recorded hashes.

```sh
python -m pip install . ./experimental/polar
for name in scifact-e5 scifact-bge fiqa-e5 fiqa-bge; do
  python -m benchmarks.inputs "$name" --output "benchmarks/data/$name"
done
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python experimental/polar/examples/benchmark.py
```

Queries and documents are both compressed. POL1 uses the packed scorer.
QUANT uses cosine over its decoded rows and the reference uses cosine over
the original rows, both in float64. Equal scores keep input order. nDCG@10
uses the relevance judgments in each input. Overlap is the share of the
float32 top ten that a codec also returns. A 384-dimensional row takes 192
bytes in either codec and 1,536 in float32. Queries are scored 32 at a time.

| Input | float32 nDCG@10 | QUANT nDCG@10 | POL1 nDCG@10 | POL1 `wide` nDCG@10 | QUANT overlap | POL1 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SciFact E5 | 0.6875 | 0.6755 | 0.6782 | 0.6790 | 81.47% | 84.27% |
| SciFact BGE | 0.7127 | 0.7122 | 0.7086 | 0.7105 | 87.50% | 90.43% |
| FiQA E5 | 0.3747 | 0.3695 | 0.3594 | 0.3727 | 77.53% | 81.56% |
| FiQA BGE | 0.4035 | 0.3958 | 0.4025 | 0.3967 | 85.42% | 88.47% |

At the same size, POL1 keeps 2.80 to 4.03 percentage points more of the
float32 top ten than QUANT. Judged relevance is mixed: each codec has the
higher nDCG@10 on two inputs. The `wide` preprocessing helps on FiQA E5 and
hurts on FiQA BGE, so measure it on your own embeddings. These are single
descriptive runs with no significance test. The script also prints the
`wide` rows for QUANT and the overlap for every row.

The script then times score generation alone. For the 57,638 FiQA E5
documents on one Apple M5 Max core with NumPy 2.6:

| Queries | float32 matrix product | POL1 packed scoring |
| ---: | ---: | ---: |
| 1 | 0.59 ms | 13.26 ms |
| 8 | 1.78 ms | 21.79 ms |
| 32 | 2.00 ms | 45.45 ms |

Each time is the median of nine runs after two warm-ups, with prepared
inputs and without encoding, ranking or I/O. The two sides use different
arithmetic and output precision. POL1 stores one eighth of the bytes, and
dense float32 scoring was faster on this host.

## Build the C library

The standalone target needs only this checkout, CMake and a C11 compiler.

```sh
cmake -S experimental/polar -B build-polar -DCMAKE_BUILD_TYPE=Release
cmake --build build-polar --config Release
```

Use [polar.h](polar.h) and the `semq_polar` static library. Projects that
add this directory with CMake can link the target directly. Pass
`-DPOLAR_FORCE_SCALAR=ON` at configuration time to select the scalar
reference. The [conformance instructions](#conformance) run the SDK and
Python tests.

## Relationship to the PHASE operator

The angular projection is shared. The meaning of a row differs. In classic
PHASE with 256 sectors each byte identifies the angle of one pair. POLAR stores
bits of several pairs in each byte, and the radius histogram determines the
tail layout. Two rows can have the same byte length and different semantics.
Dispatch on an explicit profile ID. An implementation comparing changed pairs
must reconstruct the layout of each row independently before comparing
symbols. Bytewise Hamming distance cannot identify which pairs changed.

## Binary contract

`POL1` identifies the first binary profile of POLAR.
A block consists of one eight-byte profile descriptor followed by zero or
more consecutive rows. The outer transport supplies the block length. Read the
descriptor once per block. An existing schema may carry it once for all rows
of that profile. Indices in this document start at zero.

| Offset | Bytes | Meaning |
| ---: | ---: | --- |
| 0 | 4 | Exact magic and revision `50 4f 4c 31` (ASCII `POL1`) |
| 4 | 4 | Dimension `d`, unsigned 32-bit little-endian, 16 through 65,536, divisible by 16 |
| 8 | `N × m` | Rows in input order, `m = d / 2` bytes each |

Reject a block shorter than eight bytes, an unknown signature, an invalid
dimension or a payload length not divisible by `m`. Compute the row count as
`(length - 8) / m` after those checks. A descriptor and each row have exact
lengths. There are no masks, floating-point scales, row IDs or padding in a row.
For 1,024, 1,536 and 3,072 dimensions the strides are 512, 768 and 1,536 bytes.
The descriptor adds eight bytes per block.

Every bit string of the correct row length is decodable. Applications must
supply an expected count and integrity checks if they need to detect removal of
whole rows or bit corruption. The enclosing application also tracks the model,
revision, preprocessing and identifiers. Matching profiles alone do not imply
matching embedding spaces.

Any change to the bit mapping, any normative constant or either reconstruction
rule requires a new profile identifier. An implementation may optimize the
algorithm if it returns identical bits.

## Numeric contract

The input is the exact sequence of finite binary32 values supplied by the caller.
For cosine retrieval supply unit vectors. Encoding does not normalize them.
Non-unit input is defined, including the zero vector, but loses scale outside
the representable radial range. Each pair is `(x[2i], x[2i+1])`.

Use IEEE 754 binary64 for all intermediate operations, round to nearest with
ties to even, retain subnormals and disable floating-point traps. Round every
operation individually, including square root and division. Only the two
explicit fused multiply-adds below have a single rounding. Disable fast math,
implicit contraction, reassociation and excess precision. The C reference
rejects incompatible rounding modes and failure to widen the smallest binary32
subnormal. It assumes the other preconditions of this contract.

### Sectors and radii

For each pair widen the components to binary64. Compute `s = sqrt(m)` and
`r = sqrt(x*x + y*y) * s` in that order. Do not substitute a complex modulus,
`hypot`, squared thresholds or a single square root over the scaled sum.
At an exact boundary the higher radial interval wins.

The six-bit sector `q` uses the SDK's
[canonical PHASE polynomial](../../src/core/semq_phase_atan2.h).
The following pseudocode fixes the arithmetic independently of future SDK changes.

```text
pi =  0x1.921fb54442d18p+1
c1 =  0x1.fd51f9ab0ca38p-1
c3 = -0x1.2448dcfa446afp-2
c5 =  0x1.379150b2c31bcp-4
ax = abs(x)
ay = abs(y)
if ax == 0 and ay == 0:
    theta = 0
else:
    t = min(ax, ay) / max(ax, ay)
    t2 = t * t
    theta = t * fma(fma(c5, t2, c3), t2, c1)
    if ay > ax: theta = pi/2 - theta
    if x < 0:   theta = pi - theta
    if y < 0:   theta = -theta
q = clamp(floor((theta + pi) * (64 / (2 * pi))), 0, 63)
```

Both signs of zero compare equal. The origin gives sector 32. On the negative
x axis both signs of zero for y give sector 63. No call to library atan2 is
part of this rule.

The [canonical constants](tables.h) are exact hexadecimal binary64 literals
and integer ranks. Use them directly. Their generation by a statistical fit
is outside the format. The radial bin `b` counts entries of `polar_cuts` less
than or equal to `r`, from 0 through 7.

### Base and refinement layout

Bit position `p` means bit `p % 8` of byte `p / 8` using integer division,
least significant bit first. For each pair `i`, compute
`base = (q >> 2) | (b << 4)`. Store bit `k` of this base at position
`k*m + i` for `k = 0..6`. This transposes the seven base bits across all pairs.
The tail starts at bit `7*m`.

Each pair offers three refinement candidates. Lower numeric rank wins.
The rank depends only on the base radial bin.

| Kind in wire order | Bit offered | b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A5 | `(q >> 1) & 1` | 22 | 18 | 12 | 7 | 4 | 3 | 2 | 0 |
| A6 | `q & 1` | 23 | 21 | 20 | 19 | 15 | 11 | 8 | 5 |
| R4 | `r >= polar_subcuts[b]` | 10 | 14 | 17 | 16 | 13 | 9 | 6 | 1 |

1. Select exactly the first `m` candidates in ascending lexicographic order
   of `(rank, kind, pair index)`, with A5 before A6 before R4.
2. Serialize only those selected bits in ascending **(kind, pair index)**
   order. Selection order and storage order differ.
3. End at exactly `8*m` bits. Each row starts again with a fresh allocation.

The reference counts occurrences of the eight bins. Each rank belongs to
one (kind, bin), so consuming the counts by rank gives the required quota.
Taking the earliest pairs up to that quota implements the tie rule without
sorting or allocating per-row scratch space. There is at least one candidate
of rank 14 or better per pair. Ranks 15 through 23 can never win. A6 always
follows both A5 and R4 for its bin. The possible widths (angle + radius) are
4+3, 4+4, 5+3, 5+4 and 6+4. The two subcuts for bins 2 and 3 are unreachable
under this budget.

### Decoding

Read all coarse bins first, then reconstruct the selection and its tail
positions as above. For each pair, start with `sector = base & 15` and
`K = 16`. For each selected angular bit in A5, A6 order set
`sector = 2*sector + bit` and `K = 2*K`. Use `polar_radii[b]` without R4 or
`polar_subradii[b][R4]` with it. Call this chosen centroid `c`.

- Raw binary64 output uses `u = polar_unit[K - 16 + sector]` and
  `amplitude = c / sqrt(m)`. Emit `amplitude * u[0]`, then `amplitude * u[1]`.
  Both unit coordinates are fixed table entries.
- For unit binary32 output, accumulate `sum = sum + z[j]*z[j]` from binary64
  zero in strictly increasing coordinate order over the unrounded raw output
  `z`. Compute `norm = sqrt(sum)`. Round each `z[j] / norm` to binary32.
  Every centroid is positive. The norm is always positive.

Persist the original bytes. The unit vector is a view for search. Encoding it
again may change the bins. At dimension 16, normalizing the decoded all-zero
row and re-encoding gives `00 00 00 00 ff ff 00 00`. The profile covers
codes and reconstruction. Downstream scores and ranking tie rules are separate.

## Worked example

For `d = 16`, divide every element of this array by 32 before encoding.

```text
[-2,-6, -6,-5, 6,-5, 3,6, 2,6, -3,-2, -5,5, 18,-18]
```

The bins are `1 2 2 2 1 0 2 7` and the six-bit sectors are
`12 7 24 43 44 5 56 24`. A5 wins on pairs 1, 2, 3, 6 and 7. A6 wins
on pair 7. R4 wins on pairs 5 and 7. In wire order these eight bits
are `1 0 1 0 0 0 1 0`, which gives the tail byte `45` in hexadecimal.

```text
descriptor  50 4f 4c 31 10 00 00 00
row         33 dd c4 58 91 ce 80 45
```

## Integration and conformance

[polar.h](polar.h) exposes descriptor read/write, row encoding and
both reconstructions, plus scoring. For encoding and reconstruction, use
disjoint buffers, the exact encoded length and enough
space for all `d` output components. Errors leave outputs unchanged.
The C implementation uses constant scratch space and linear time.
It transposes eight adjacent pairs at a time. The scalar path uses three
comparisons per bin. The vector paths count how many of the seven thresholds are met
in parallel across pairs. A pair receives a refinement if its occurrence index
within the bin is below that bin's quota. Empty refinement slots use a masked
access to the preceding bit, so a cursor at the end never overruns the row.
The normalized path temporarily writes table indices into its own output
buffer. It reconstructs the products from those indices for the final division
without reparsing the tail or rounding the intermediate values to binary32.

### Scoring compressed rows

Use `polar_score_rows` for one encoded query against a contiguous array of
encoded documents with the same dimension and `POL1` profile. Pass the row
bytes after the descriptor. The function writes one double per document in
input order. Larger scores indicate closer matches.

```c
/* All three rows have d = 1024. The first row is also the query. */
double scores[3];
int status = polar_score_rows(1024, rows, 512, rows, 3 * 512, scores, 3);
if (status == POLAR_OK) {
    /* scores[1] compares row 0 with row 1. */
}
```

The operation follows this cosine scoring rule for reconstructed coordinates. Let `u` and `v`
denote the mathematical outputs of `polar_decode` for the query and one document.
For each coordinate in increasing order, the scoring contract is

```text
L = sqrt(sum(u[i] * u[i]))
q[i] = binary32(u[i] / L)
x[i] = binary32(v[i])
score = sum(x[i] * q[i]) / sqrt(sum(x[i] * x[i]))
```

Promote the two rounded values to binary64 before multiplication and keep
each sum in binary64 in coordinate order. A product of two widened binary32
values has at most 48 significant bits and fits exactly in binary64. The
AArch64 NEON scoring path uses explicit fused multiply-add on these operands
only, accumulating the dot product and squared norm in separate lanes. This
preserves the rounding of separate multiplication and addition. The location
of the binary32 rounding matters. Swapping the inputs can change the low bits and a
self-score may be slightly above or below one. The function does not clamp
scores. For stable rankings use the original row index to break ties.

The [reader](polar_reader.h) derives each row's allocation independently.
It combines each radius index and sector index into a local key. The first
pass computes the query norm. The scoring pass consumes eight pairs at a time
and shares the query block across up to 64 documents. For at least 2,688
document pairs per call it prepares a table with 24 radii and 112 sectors,
padded to 128 sectors per radius. Smaller batches compute only the pairs used.
The table occupies 24 KiB of stack space. On little-endian AArch64 the
reader also uses a 2 KiB read-only table to expand each bit plane byte into
eight lanes. Products between the query and documents are computed as each
block is read. Temporary space is bounded
independently of the dimension and the document count. The caller provides
the output. There are no heap allocations, per-document side tables, or
full-length floating-point vectors. The calculation still uses floating-point
arithmetic on the selected representatives.

The query may alias a document. The score buffer must be disjoint from both
inputs. Empty batches require a valid query and zero document bytes. They
allow null document and score pointers. The byte counts must match exactly.
The caller checks the profile descriptor and supplies space for all scores.

### Scoring a batch of queries

Use `polar_score_batch` when several queries are ready for the same documents.
It runs on the calling thread. Each score has the same bits as the corresponding
`polar_score_rows` result. Input buffers contain contiguous rows with the same
dimension and profile, starting after the descriptor.

```c
/* Two 1,024-dimensional queries and three documents, 512 bytes per row. */
double scores[2 * 3];
int status = polar_score_batch(1024, queries, 2 * 512, 2,
                              documents, 3 * 512, 3, scores);
if (status == POLAR_OK) {
    /* scores[1 * 3 + 2] compares the second query with the third document. */
}
```

For `Q` queries and `N` documents the caller supplies `Q * N` doubles in
query-major order. Check that the product fits before allocating the buffer.
The query and document buffers may overlap. Keep the output disjoint from both.
The function checks the dimension, both exact byte counts, pointers and output
size arithmetic before scoring. An empty matrix skips floating-point operations.
A zero-length buffer may be null. A single query uses the existing scorer.

For each group of up to 32 queries, the scorer reads each document once and
shares its norm and decoded coordinates across the group. It prepares one
block of eight coordinate pairs per query at a time for each document tile.
AArch64 NEON accumulates independent queries in adjacent lanes. Both SIMD and
scalar paths keep each dot product in coordinate order. Larger batches repeat
the document scan for each group. The scratch space is bounded independently
of both counts and the dimension. It uses the stack, so applications with
small worker stacks should check their compiler's stack usage. To bound output
memory, call the function on contiguous slices of the documents or queries.

### Encoder implementations

The encoder selects its implementation at compile time. Little-endian AArch64
uses NEON. On x86-64, compile `polar.c` with `-mavx2 -mfma` only for a
target known to support both features. Other builds use scalar C.
`-DPOLAR_FORCE_SCALAR=1` selects the scalar reference for differential tests.
This standalone profile has no runtime CPU dispatcher. Use strict floating-point
semantics for all builds, including `-ffp-contract=off -fno-fast-math` on
GCC and Clang.

Both SIMD paths check finiteness before writing the row, process eight
pairs in source order, and evaluate the two polynomial steps with explicit
fused operations in binary64. NEON also packs the refinement bits in blocks.
A single cut in the ranked list can partially admit at most one priority
class. Prefix counts select that class's first eligible pairs, including when
its quota runs out mid-block. The output layout and the decoder are shared.

### Conformance

The [native test](test_polar.c) runs with the SDK's CTest suite. From the checkout root, after installing the experimental package, run

```sh
cmake -S . -B build -DSEMQ_BUILD_TESTS=ON
cmake --build build --config Debug
ctest --test-dir build -C Debug -R experimental.polar --output-on-failure
python -m pip install pytest
python -m pytest -q experimental/polar/tests
```

On x86-64 with GCC or Clang, the suite also builds `test_polar_avx2`, the
same test linked against `polar.c` compiled with `-mavx2 -mfma`. CTest lists
it as `experimental.polar_avx2` when the build machine supports both features.
The Python tests also compare the installed kernel, byte for byte, with an
[independent encoder](tests/test_reference.py) that follows this document and
sorts every refinement candidate.

The constants occupy 2,128 bytes per implementation. Their SHA-256 is
`8caf06b8ba29abb59605e4297e5059a194c34af506b279d51b1433290d86367b`.
Hash the six arrays in declaration and row-major order, writing 263 little-endian
binary64 values followed by 24 unsigned bytes with no padding. The tests pin
that digest, the descriptor, known rows, raw and normalized output, radial
thresholds, ties, invalid inputs, representative round trips, directional
search scores and batch sizes on both sides of the table and tile boundaries.
