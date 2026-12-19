#!/usr/bin/env python3
"""Calibrate the ranking rate on this machine before launching a full pass (S4.2).

The 0.3457 s/query figure S4 is budgeted on was measured on an Arena vCPU, not on the
target laptop. This tool measures the real rate on a small sample, optionally checking
parity against ``ExactIndex``, and projects the full-pass duration. Run it *before*
authorising a 40-minute P1 pass.

    python tools/s4_benchmark.py --embeddings D:/.../embeddings.npy \
        --sha256 F0BC7F10... --queries 50 --parity 20

Writes nothing; prints a JSON block suitable for pasting into a report.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m1 import config  # noqa: E402
from m1.embedding.artifacts import ArtifactError, ArtifactSpec, inspect  # noqa: E402
from m1.retrieval.corpus import search  # noqa: E402
from m1.retrieval.index import ExactIndex  # noqa: E402


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--sha256", required=True, help="expected file digest (K15: no override)")
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--parity", type=int, default=20, help="queries used for the ExactIndex check")
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--count", type=int, default=10_000)
    args = parser.parse_args(argv)

    try:
        info = inspect(ArtifactSpec(
            path=args.embeddings,
            expected_shape=(args.count, config.EMBED_DIM),
            file_sha256=args.sha256,
            role="image",
        ))
    except ArtifactError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    # The probe reads the payload only after the digest check passes above.
    try:
        import numpy as np  # noqa: PLC0415
    except ImportError:
        print("REFUSED: this calibration needs numpy on the operator machine", file=sys.stderr)
        return 2
    matrix = np.load(info.path).astype("float64")
    ids = list(range(int(matrix.shape[0])))
    vectors = [tuple(row) for row in matrix]

    sample = min(args.queries, len(vectors))
    queries = vectors[:sample]
    started = time.perf_counter()
    outcome = search(ids, vectors, queries, args.k, chunk_rows=config.CHUNK_ROWS)
    elapsed = time.perf_counter() - started
    per_query = elapsed / sample

    timings = []
    for row in queries[: min(5, sample)]:
        one = time.perf_counter()
        search(ids, vectors, [row], args.k, chunk_rows=config.CHUNK_ROWS)
        timings.append(time.perf_counter() - one)

    report = {
        "schema": "m1.s4.benchmark/1",
        "payload": {"path": str(info.path), "sha256": info.file_sha256, "shape": list(info.shape)},
        "corpus": len(ids),
        "queries_timed": sample,
        "k": args.k,
        "seconds_total": elapsed,
        "seconds_per_query": per_query,
        "seconds_per_query_median_5": statistics.median(timings),
        "projected": {
            "p1_7000_queries_s": per_query * 7_000,
            "p2_2000_queries_s": per_query * 2_000,
            "p1_minutes": round(per_query * 7_000 / 60, 1),
            "p2_minutes": round(per_query * 2_000 / 60, 1),
        },
        "boundary_ties": outcome.boundary_ties,
    }

    if args.parity:
        index = ExactIndex(ids, vectors, metric="cosine")
        n = min(args.parity, sample)
        reference = index.search_many(queries[:n], args.k)
        mismatches = 0
        for got, ref in zip(outcome.results[:n], reference):
            if [r.item_id for r in got] != [r.item_id for r in ref] or any(
                a.score != b.score for a, b in zip(got, ref)
            ):
                mismatches += 1
        report["parity"] = {"checked": n, "mismatches": mismatches,
                            "verdict": "exact" if mismatches == 0 else "MISMATCH — stop"}

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("parity", {}).get("verdict", "exact") == "exact" else 3


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
