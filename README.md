# SEMQ

**Deterministic symbolic states for float32 vectors.**

[![test](https://github.com/The-SEMQ-Group/semq/actions/workflows/test.yml/badge.svg)](https://github.com/The-SEMQ-Group/semq/actions/workflows/test.yml)
[![docs](https://github.com/The-SEMQ-Group/semq/actions/workflows/docs.yml/badge.svg)](https://github.com/The-SEMQ-Group/semq/actions/workflows/docs.yml)
[![license](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-blue.svg)](https://github.com/The-SEMQ-Group/semq/blob/main/LICENSE.md)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://github.com/The-SEMQ-Group/semq/tree/main/bindings/python)
[![Rust](https://img.shields.io/badge/Rust-binding-000000?logo=rust&logoColor=white)](https://github.com/The-SEMQ-Group/semq/blob/main/bindings/rust/semq/README.md)
[![Go](https://img.shields.io/badge/Go-binding-00ADD8?logo=go&logoColor=white)](https://github.com/The-SEMQ-Group/semq/tree/main/bindings/go)
[![TypeScript](https://img.shields.io/badge/TypeScript%2FWASM-binding-3178C6?logo=typescript&logoColor=white)](https://github.com/The-SEMQ-Group/semq/tree/main/bindings/ts)

When you re-embed a corpus (new GPU, new batch size, a library bump, a
model update), you need to know what changed and which rows are affected.
SEMQ turns unit-norm `float32` vectors produced by your embedding or feature
pipeline into compact symbolic rows kept under your ids. Each state has a
SHA-256 identity derived from its configuration, ids, rows and manifest.
Use `diff` to locate added, removed and changed symbolic rows, and `Floor`
to compare rebuilds with noise measured from your own pipeline.

A rebuild on another device or with another batch size can alter the
floating-point values, even when the corpus and encoder are unchanged.
A hash of the raw floats detects byte changes but does not identify the
affected rows. Small floating-point changes can leave the encoded rows
unchanged when they do not cross quantization boundaries.

A floor measured from unchanged rebuilds provides a baseline for evaluating
candidate states. The default gate compares aggregate change statistics;
the optional per-row check also fails the verdict when any changed row's
Hamming distance exceeds the floor's observed maximum, and lists those rows.
Passing means the candidate stayed within the measured limits; it does not
establish semantic equivalence.

Build with our Python, Rust, Go, and TypeScript/WASM bindings, or call the C core directly.

SEMQ does not generate embeddings, train a model, normalize vectors, or
search. The input is unit-norm, finite `float32`.

## What the SDK provides

| Need | SEMQ capability |
| --- | --- |
| Compact representation | quant, phase and orbit operators, one `CodecConfig` each |
| A state with an identity | `Encoding`: sorted ids, canonical rows, a manifest, `content_digest` and `state_id` |
| Persistence | The `.semq` file format, validated on load before any allocation |
| Change detection | `Diff`: added, removed and changed rows with hamming distances |
| A rebuild gate | `Floor` measured from null rebuilds (the unchanged corpus encoded again) and bound to its reference; `semq diff --floor` |
| Deployment targets | Python, Rust, Go, and TypeScript/WebAssembly |

With identical `float32` inputs and encoding settings, the bindings produce
the same encoded rows on supported platforms. Reproducing the full state
also requires the same ids and manifest. Shared
[conformance vectors](https://github.com/The-SEMQ-Group/semq/blob/main/tests/conformance/README.md)
check bytes and gate verdicts across bindings and platforms in CI.

### Experimental POLAR operator

[POLAR](https://github.com/The-SEMQ-Group/semq/blob/main/experimental/polar/README.md)
is available in the source checkout. It jointly
quantizes angle and local radius at four bits per dimension and scores
compressed rows directly. The experiment includes a standalone C library
and a separate Python package. The SDK and its `.semq` format stay unchanged.

## Where it fits

```text
embedding model → float32 unit-norm vectors → SEMQ state (.semq) → diff, floor, verdict
```

## Install

Install the binding for your language from its registry:

```sh
pip install semq                                    # Python 3.11+
cargo add semq                                      # Rust 1.77+, with a C compiler and CMake 3.20+
go get github.com/The-SEMQ-Group/semq/bindings/go   # Go 1.21+, with cgo and a C compiler
npm install @semq/sdk                               # Node.js 22+ or a browser bundler
```

See [Installation](https://github.com/The-SEMQ-Group/semq/blob/main/docs/installation.md)
for each language, and [CONTRIBUTING](https://github.com/The-SEMQ-Group/semq/blob/main/CONTRIBUTING.md)
to build from a clone of this repository.

## Encode, save and compare

Three embeddings of dimension 4 under your own ids, no model or dataset
needed. Encode them, save the state, load it back and diff it against a
rebuild in which `doc-3` changed:

```python
import numpy as np
from semq import Codec, Encoding

vectors = np.array([
    [0.6, 0.8, 0.0, 0.0],
    [0.0, 0.6, 0.8, 0.0],
    [0.0, 0.0, 0.6, 0.8],
], dtype=np.float32)
ids = ["doc-1", "doc-2", "doc-3"]
manifest = {"encoder": "example-encoder", "encoder_revision": "1"}

codec = Codec.quant(dim=4, bins=4)
codec.encode(vectors, ids=ids, manifest=manifest).save("corpus.semq")

reference = Encoding.load("corpus.semq")
print(reference)

rebuilt = vectors.copy()
rebuilt[2] = [0.8, 0.0, 0.0, 0.6]  # doc-3 changed
print(reference.diff(codec.encode(rebuilt, ids=ids, manifest=manifest)))
```

Expected output:

```text
Encoding(3 rows, quant(dim=4, bins=4), state_id 6e6f8a89bae4...)
1 of 3 rows changed: doc-3 (hamming 3). 0 added, 0 removed.
```

`diff.as_dict()` is the machine-readable
[report](https://github.com/The-SEMQ-Group/semq/blob/main/docs/reference/contracts.md#report-schema). To tell a change like
this from the noise of a rebuild that changed nothing, measure a floor from
null rebuilds and gate against it: the [quickstart](https://github.com/The-SEMQ-Group/semq/blob/main/docs/quickstart.md) does
that in four languages, and [Gate a rebuild](https://github.com/The-SEMQ-Group/semq/blob/main/docs/guides/gate-a-rebuild.md)
from the command line.

## Documentation

Read the [SDK documentation site](https://docs.thesemqgroup.ai/) or
browse its [source landing page](https://github.com/The-SEMQ-Group/semq/blob/main/docs/index.md).

| Task | Start here |
| --- | --- |
| Understand states, identities, diffs and floors | [Concepts](https://github.com/The-SEMQ-Group/semq/blob/main/docs/concepts.md) |
| Gate an embedding rebuild | [Gate a rebuild](https://github.com/The-SEMQ-Group/semq/blob/main/docs/guides/gate-a-rebuild.md), [CLI](https://github.com/The-SEMQ-Group/semq/blob/main/docs/reference/cli.md) |
| Choose a configuration | [Configuration guide](https://github.com/The-SEMQ-Group/semq/blob/main/docs/guides/choosing-a-config.md) |
| Look up a binding operation | [API reference](https://github.com/The-SEMQ-Group/semq/blob/main/docs/reference/index.md) |
| Read the byte and verdict contracts | [Core contracts](https://github.com/The-SEMQ-Group/semq/blob/main/docs/reference/contracts.md), [file format](https://github.com/The-SEMQ-Group/semq/blob/main/docs/reference/file-format.md) |
| Compare measured quality and storage | [Benchmark overview](https://github.com/The-SEMQ-Group/semq/blob/main/docs/benchmarks/index.md) |
| Check the bytes every binding must produce | [Conformance vectors](https://github.com/The-SEMQ-Group/semq/blob/main/tests/conformance/README.md) |
| Upgrade an installation | [Compatibility and migration](https://github.com/The-SEMQ-Group/semq/blob/main/docs/compatibility.md), [changelog](https://github.com/The-SEMQ-Group/semq/blob/main/CHANGELOG.md) |
| Contribute or maintain the SDK | [Contributor guide](https://github.com/The-SEMQ-Group/semq/blob/main/CONTRIBUTING.md) |
| Report a vulnerability | [Security policy](https://github.com/The-SEMQ-Group/semq/blob/main/SECURITY.md) |

## License and community

The SDK is licensed under the [PolyForm Noncommercial License 1.0.0](https://github.com/The-SEMQ-Group/semq/blob/main/LICENSE.md).
Production use by companies, and any other use the license does not permit,
requires a separate license from The SEMQ Group Inc.; write to
**licensing@thesemqgroup.ai**. The [licensing FAQ](https://www.thesemqgroup.ai/licensing)
answers common questions about permitted use.
See [NOTICE](https://github.com/The-SEMQ-Group/semq/blob/main/NOTICE) for the required notice and the
[Code of Conduct](https://github.com/The-SEMQ-Group/semq/blob/main/CODE_OF_CONDUCT.md) for community expectations. The npm
package also includes the third-party components listed in
[THIRD_PARTY_LICENSES](https://github.com/The-SEMQ-Group/semq/blob/main/THIRD_PARTY_LICENSES).
