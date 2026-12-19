"""S9-core — full-size synthetic benchmark for the exact index.

Settles one open question from S5: the 12-minute figure for a 2,000-query pass was a
1,000-row measurement **extrapolated linearly**. This script measures the real shape
(7,000 × 1,024 by default) so that number can stop being provisional.

No dataset, no GPU, no FAISS, no numpy — synthetic uniform vectors only, generated
from a seeded PRNG so a re-run on another machine produces the same workload.

Output separates **measured** quantities (observed in this run) from **extrapolated**
ones (scaled from a measurement, therefore a model), because the difference is what
made the earlier number provisional in the first place.

Usage:
    python3 tools/benchmark_index.py                 # full size
    python3 tools/benchmark_index.py --quick         # smoke test, ~1 s
    python3 tools/benchmark_index.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m1.retrieval.index import ExactIndex  # noqa: E402


def synth_vectors(rows: int, dim: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(rows)]


def synth_queries(count: int, dim: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed + 1)
    return [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(count)]


def oracle_topk(vectors: list[list[float]], ids: list[int], query: list[float], k: int):
    """Independent reference: plain ``sum``, no fsum, no shared ranking code."""
    query_norm = math.sqrt(sum(x * x for x in query))
    scored = []
    for item_id, vector in zip(ids, vectors):
        dot = sum(a * b for a, b in zip(query, vector))
        norm = math.sqrt(sum(x * x for x in vector))
        scored.append((-(dot / (query_norm * norm)), item_id))
    scored.sort()
    return [(item_id, -neg) for neg, item_id in scored[:k]]


def rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return float("nan")
    return float("nan")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=7000)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--oracle-queries", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20251219)
    parser.add_argument("--quick", action="store_true", help="600 x 64 smoke workload")
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args(argv)

    rows, dim = (600, 64) if args.quick else (args.rows, args.dim)
    ids = list(range(rows))

    print(f"MMed-RAG M1 · synthetic index benchmark · python {sys.version.split()[0]}")
    print(f"rows={rows} dim={dim} k={args.k} queries={args.queries} oracle_queries={args.oracle_queries}")

    t0 = time.perf_counter()
    vectors = synth_vectors(rows, dim, args.seed)
    t_generate = time.perf_counter() - t0
    rss_after_gen = rss_mb()

    tracemalloc.start()
    t0 = time.perf_counter()
    index = ExactIndex(ids, vectors)
    t_build = time.perf_counter() - t0
    _, peak_build = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_build = rss_mb()

    queries = synth_queries(args.queries, dim, args.seed)
    timings = []
    results = []
    for query in queries:
        started = time.perf_counter()
        results.append(index.search(query, args.k))
        timings.append(time.perf_counter() - started)

    oracle_queries = queries[: args.oracle_queries]
    oracle_timings = []
    oracle_results = []
    for query in oracle_queries:
        started = time.perf_counter()
        oracle_results.append(oracle_topk(vectors, ids, query, args.k))
        oracle_timings.append(time.perf_counter() - started)

    agreements = 0
    deltas = []
    for got, want in zip(results[: args.oracle_queries], oracle_results):
        if [row.item_id for row in got] == [item_id for item_id, _ in want]:
            agreements += 1
        for row, (_, score) in zip(got, want):
            deltas.append(abs(row.score - score))

    mean_search = sum(timings) / len(timings)
    mean_oracle = sum(oracle_timings) / len(oracle_timings)
    provisional = 0.35

    print()
    print("MEASURED in this run")
    print(f"  generation            {t_generate:9.2f} s   ({rows * dim:,} float64 values)")
    print(f"  index construction    {t_build:9.2f} s   {rows / t_build:,.0f} vectors/s")
    print(f"  tracemalloc peak      {peak_build / 2**20:9.1f} MB  (index object only)")
    print(f"  RSS after generation  {rss_after_gen:9.1f} MB")
    print(f"  RSS after build       {rss_after_build:9.1f} MB  (+{rss_after_build - rss_after_gen:.1f} MB)")
    print(f"  index search          {mean_search:9.4f} s/query  (min {min(timings):.4f}, max {max(timings):.4f}, n={len(timings)})")
    print(f"  oracle search         {mean_oracle:9.4f} s/query  (min {min(oracle_timings):.4f}, max {max(oracle_timings):.4f}, n={len(oracle_timings)})")
    print(f"  oracle speed ratio    {mean_oracle / mean_search:9.2f}×  slower than the index")
    print(f"  parity                {agreements}/{args.oracle_queries} identical id sequences, "
          f"max |Δscore| = {max(deltas):.2e}")

    pass_2k = mean_search * 2000
    sweep_7k = mean_search * 7000
    print()
    print("EXTRAPOLATED from the per-query measurement above (linear in query count — a model, not a measurement)")
    print(f"  2,000-query pass (P2) {pass_2k:9.1f} s  = {pass_2k / 60:.1f} min")
    print(f"  7,000-query sweep (P1){sweep_7k:8.1f} s  = {sweep_7k / 3600:.2f} h")
    print(f"  oracle equivalent     {mean_oracle * 7000 / 3600:9.2f} h for the same 7,000 queries")

    ratio = mean_search / provisional
    verdict = "CONFIRMED" if 0.5 <= ratio <= 2.0 else "REJECTED"
    print()
    print(f"PROVISIONAL figure was {provisional:.2f} s/query at this shape; measured {mean_search:.4f} s/query "
          f"(ratio {ratio:.2f}×) -> {verdict}")

    payload = {
        "workload": {"rows": rows, "dim": dim, "k": args.k, "queries": len(queries),
                     "oracle_queries": len(oracle_queries), "seed": args.seed, "quick": args.quick},
        "measured": {
            "generation_s": t_generate,
            "build_s": t_build,
            "build_vectors_per_s": rows / t_build,
            "peak_tracemalloc_bytes": peak_build,
            "rss_after_generation_mb": rss_after_gen,
            "rss_after_build_mb": rss_after_build,
            "search_mean_s": mean_search,
            "search_min_s": min(timings),
            "search_max_s": max(timings),
            "oracle_mean_s": mean_oracle,
            "oracle_ratio": mean_oracle / mean_search,
            "parity_agreements": agreements,
            "parity_queries": args.oracle_queries,
            "parity_max_score_delta": max(deltas),
        },
        "extrapolated": {
            "pass_2000_queries_s": pass_2k,
            "sweep_7000_queries_s": sweep_7k,
            "oracle_7000_queries_s": mean_oracle * 7000,
        },
        "provisional_comparison": {"assumed_s_per_query": provisional, "ratio": ratio, "verdict": verdict},
    }
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nJSON written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
