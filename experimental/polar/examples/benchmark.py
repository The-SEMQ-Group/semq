# Copyright (c) 2026 The SEMQ Group Inc.
# Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.

"""Compare POL1 with float32 and four-bit QUANT on the frozen SciFact and FiQA inputs.

Opt-in and outside the tests. Install the SDK and this package, then fetch each
input once with ``python -m benchmarks.inputs NAME --output benchmarks/data/NAME``.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from search import wide
from semq_polar import PolarCodes

from semq import Codec

ROOT = Path(__file__).resolve().parents[3]
NAMES = ("scifact-e5", "scifact-bge", "fiqa-e5", "fiqa-bge")
FIELDS = ("queries", "corpus", "qrel_query", "qrel_document", "qrel_score")


def load_relevance():
    """The nDCG used by the SDK benchmarks, loaded without importing them all."""
    path = ROOT / "benchmarks/relevance.py"
    spec = importlib.util.spec_from_file_location("relevance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(name, data):
    registry = json.loads((ROOT / "benchmarks/configs/frozen-inputs.json").read_text())
    files = {spec["file"]: spec for spec in registry["inputs"][name]["files"]}
    path = data / name / "embeddings.npz"
    if not path.is_file():
        raise SystemExit(
            f"Missing {path}. Fetch it with:\n"
            f"  python -m benchmarks.inputs {name} --output {path.parent}"
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != files[path.name]["sha256"]:
        raise SystemExit(f"{path} does not match benchmarks/configs/frozen-inputs.json")
    with np.load(path) as arrays:
        return {field: arrays[field] for field in FIELDS}


def unit(x):
    x = x.astype(np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def quant(x):
    """Unit float64 rows decoded from four-bit QUANT, and the stored row bytes."""
    codec = Codec.quant(x.shape[1], 8)
    encoding = codec.encode(x, ids=np.arange(len(x), dtype=np.uint64))
    return unit(codec.decode(encoding)), encoding.rows.shape[1]


def top(scores, k=10):
    """The k best document rows per query. Equal scores keep input order."""
    thresholds = np.partition(scores, -k, axis=1)[:, -k]
    ranked = []
    for row, threshold in zip(scores, thresholds, strict=True):
        ids = np.flatnonzero(row >= threshold)
        ranked.append(ids[np.argsort(-row[ids], kind="stable")[:k]])
    return np.vstack(ranked)


def dense_ranking(queries, documents, batch):
    """Cosine over unit float64 rows."""
    starts = range(0, len(queries), batch)
    return np.vstack([top(queries[i : i + batch] @ documents.T) for i in starts])


def packed_ranking(queries, documents, space, batch):
    """The POL1 scorer over packed queries and packed documents."""
    docs = PolarCodes.encode(documents, space=space)
    ranked = []
    for i in range(0, len(queries), batch):
        block = PolarCodes.encode(queries[i : i + batch], space=space)
        ranked.append(top(block.score(docs)))
    return np.vstack(ranked)


def quality(name, arrays, relevance, batch):
    """Judged nDCG@10 and overlap with the float32 top ten, for every method."""
    corpus, queries = arrays["corpus"], arrays["queries"]
    d = corpus.shape[1]
    reference = dense_ranking(unit(queries), unit(corpus), batch)
    runs = [("float32", "direct", 4 * d, reference)]
    for preprocessing in ("direct", "wide"):
        mix = wide if preprocessing == "wide" else np.asarray
        docs, asked = mix(corpus), mix(queries)
        decoded, row_bytes = quant(docs)
        ids = dense_ranking(quant(asked)[0], decoded, batch)
        runs.append(("quant, 8 bins", preprocessing, row_bytes, ids))
        ids = packed_ranking(asked, docs, f"{name}/{preprocessing}", batch)
        runs.append(("pol1", preprocessing, d // 2, ids))
    records = []
    for method, preprocessing, row_bytes, ids in runs:
        ndcg, judged = relevance.ndcg(arrays, ids, 0)
        shared = [len(set(a) & set(b)) for a, b in zip(reference, ids, strict=True)]
        records.append(
            {
                "method": method,
                "preprocessing": preprocessing,
                "row_bytes": row_bytes,
                "query_batch": batch,
                "ndcg_at_10": float(ndcg[judged].mean()),
                "top_10_overlap": float(np.mean(shared)) / reference.shape[1],
            }
        )
    return records


def latency(name, arrays, counts=(1, 8, 32), warm=2, timed=9):
    """Median milliseconds to score prepared queries against the whole corpus.

    The float32 side is one matrix product over unit rows. Encoding, ranking
    and I/O are left out, and the two sides alternate to share any drift.
    """
    dense = unit(arrays["corpus"]).astype(np.float32)
    docs = PolarCodes.encode(arrays["corpus"], space=name)
    records = []
    for n in counts:
        rows = arrays["queries"][:n]
        asked, packed = unit(rows).astype(np.float32), PolarCodes.encode(rows, space=name)
        elapsed = {"float32": [], "pol1": []}
        for run in range(warm + timed):
            for method in ("float32", "pol1") if run % 2 else ("pol1", "float32"):
                start = perf_counter()
                if method == "float32":
                    asked @ dense.T
                else:
                    packed.score(docs)
                elapsed[method].append(1000 * (perf_counter() - start))
        records.append(
            {
                "queries": len(rows),
                "float32_ms": median(elapsed["float32"][warm:]),
                "pol1_ms": median(elapsed["pol1"][warm:]),
            }
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=NAMES, help="frozen input names")
    parser.add_argument("--data", type=Path, default=ROOT / "benchmarks/data")
    parser.add_argument("--batch", type=int, default=32, help="queries per score call")
    parser.add_argument("--json", type=Path, help="also write the records here")
    args = parser.parse_args()
    relevance = load_relevance()
    report = []
    for name in args.names:
        arrays = load(name, args.data)
        queries, corpus = arrays["queries"], arrays["corpus"]
        entry = {
            "input": name,
            "queries": len(queries),
            "documents": len(corpus),
            "dimension": corpus.shape[1],
            "quality": quality(name, arrays, relevance, args.batch),
            "latency": latency(name, arrays),
        }
        report.append(entry)
        print(f"\n{name}: {len(queries)} queries, {len(corpus)} documents")
        print("| Method | Preprocessing | Row bytes | nDCG@10 | Top-10 overlap |")
        print("| --- | --- | ---: | ---: | ---: |")
        for r in entry["quality"]:
            print(
                f"| {r['method']} | {r['preprocessing']} | {r['row_bytes']} "
                f"| {r['ndcg_at_10']:.4f} | {r['top_10_overlap']:.2%} |"
            )
        print("\n| Queries | float32 product, ms | POL1 packed scoring, ms |")
        print("| ---: | ---: | ---: |")
        for r in entry["latency"]:
            print(f"| {r['queries']} | {r['float32_ms']:.2f} | {r['pol1_ms']:.2f} |")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
