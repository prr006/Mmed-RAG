"""Chunked exact search over an embedding matrix (S4.0, G-RETR group D).

Why this exists rather than ``ExactIndex`` alone: the reference index materialises
every score for every query, which at production size is fine in float64 per block
but wasteful in one shot. Here the query axis is chunked, the accumulation stays
float64, and the ranking rule is delegated to :func:`m1.retrieval.ranking.rank_candidates`
so there is exactly one definition of a tie.

The arithmetic is deliberately identical to ``ExactIndex`` — ``math.fsum`` over
element-wise products, divided by the product of the norms — so parity is exact
rather than approximate, and any disagreement is a real bug rather than a rounding
artefact.

Two invariants are inherited, not reinvented:

* **never clamp**: ``k`` larger than the searchable pool raises instead of quietly
  returning fewer neighbours (X-C5), because a short result looks like agreement
  and is not;
* **exclusions consume no slots**: ``k`` counts returned neighbours, so a
  self-excluding diagnostic still gets ``k`` of them.

A *boundary tie* is an exact score equality between position ``k`` and ``k + 1``.
It is counted and reported because it is the only situation in which a ranked list
is genuinely ambiguous; it is never silently absorbed.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Iterable, Sequence

from m1 import config
from m1.data.schema import M1Error
from m1.retrieval.index import l2_norm
from m1.retrieval.ranking import Ranked, rank_candidates

METRICS = ("cosine", "ip")


class CorpusSearchError(M1Error):
    """The search cannot be performed as asked (bad k, empty pool, unknown metric)."""


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    """Ranked results plus the facts a run record has to carry."""

    results: tuple[tuple[Ranked, ...], ...]
    boundary_ties: int
    chunk_rows: int
    query_count: int
    corpus_count: int

    def ids(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(row.item_id for row in query) for query in self.results)


def _score(vector: Sequence[float], norm: float, query: Sequence[float], query_norm: float, metric: str) -> float:
    dot = math.fsum(map(operator.mul, vector, query))
    if metric == "ip":
        return dot
    return dot / (norm * query_norm)


def search(
    ids: Sequence[int],
    vectors: Sequence[Sequence[float]],
    queries: Sequence[Sequence[float]],
    k: int,
    *,
    exclude_ids: Iterable[int] = frozenset(),
    chunk_rows: int = config.CHUNK_ROWS,
    metric: str = "cosine",
) -> SearchOutcome:
    """Exact top-``k`` for every query, in float64, with deterministic ties."""
    if metric not in METRICS:
        raise CorpusSearchError(f"unknown metric {metric!r}; known: {METRICS}")
    if k < 1:
        raise CorpusSearchError(f"k must be >= 1, got {k}")
    if chunk_rows < 1:
        raise CorpusSearchError(f"chunk_rows must be >= 1, got {chunk_rows}")
    if not ids:
        raise CorpusSearchError("cannot search an empty corpus")
    if len(ids) != len(vectors):
        raise CorpusSearchError(f"{len(ids)} ids vs {len(vectors)} vectors")
    if len(set(int(i) for i in ids)) != len(ids):
        raise CorpusSearchError("duplicate ids in the corpus")

    corpus_ids = [int(i) for i in ids]
    rows = [tuple(float(x) for x in vector) for vector in vectors]
    dim = len(rows[0]) if rows else 0
    for item_id, row in zip(corpus_ids, rows):
        if len(row) != dim:
            raise CorpusSearchError(f"vector[{item_id}] has dim {len(row)}, expected {dim}")

    norms = [l2_norm(row) for row in rows]
    if metric == "cosine":
        for item_id, norm in zip(corpus_ids, norms):
            if norm == 0.0:
                raise CorpusSearchError(f"corpus vector[{item_id}] is all zeros; cosine undefined")

    excluded = {int(i) for i in exclude_ids}
    keep = [i for i, item_id in enumerate(corpus_ids) if item_id not in excluded]
    if not keep:
        raise CorpusSearchError("every candidate was excluded")
    if k > len(keep):
        # X-C5: never clamp — a short result looks like agreement and is not.
        raise CorpusSearchError(
            f"k={k} exceeds {len(keep)} searchable candidates after exclusions"
        )

    kept_ids = [corpus_ids[i] for i in keep]
    kept_rows = [rows[i] for i in keep]
    kept_norms = [norms[i] for i in keep]

    results: list[tuple[Ranked, ...]] = []
    boundary_ties = 0
    for start in range(0, len(queries), chunk_rows):
        block = queries[start : start + chunk_rows]
        for raw_query in block:
            query = tuple(float(x) for x in raw_query)
            if len(query) != dim:
                raise CorpusSearchError(f"query has dim {len(query)}, expected {dim}")
            query_norm = l2_norm(query)
            if metric == "cosine" and query_norm == 0.0:
                raise CorpusSearchError("query is all zeros; cosine is undefined")
            scores = [
                _score(row, norm, query, query_norm, metric)
                for row, norm in zip(kept_rows, kept_norms)
            ]
            ranked = rank_candidates(kept_ids, scores)
            if len(ranked) > k and ranked[k - 1].score == ranked[k].score:
                boundary_ties += 1
            results.append(tuple(ranked[:k]))

    return SearchOutcome(
        results=tuple(results),
        boundary_ties=boundary_ties,
        chunk_rows=int(chunk_rows),
        query_count=len(queries),
        corpus_count=len(kept_ids),
    )


def compare_outcomes(
    left: SearchOutcome, right: SearchOutcome, *, context: str = "search"
) -> list[str]:
    """Differences between two outcomes; empty means parity."""
    problems: list[str] = []
    if left.query_count != right.query_count:
        problems.append(f"{context}: query counts {left.query_count} vs {right.query_count}")
    if len(left.results) != len(right.results):
        problems.append(f"{context}: {len(left.results)} vs {len(right.results)} result rows")
        return problems
    for index, (a, b) in enumerate(zip(left.results, right.results)):
        if [row.item_id for row in a] != [row.item_id for row in b]:
            problems.append(f"{context}: query {index} ids differ {[r.item_id for r in a]} vs {[r.item_id for r in b]}")
        for x, y in zip(a, b):
            if x.score != y.score:
                problems.append(f"{context}: query {index} item {x.item_id} score {x.score} vs {y.score}")
    return problems


def assert_parity(left: SearchOutcome, right: SearchOutcome, *, context: str = "search") -> None:
    """Raise unless the two outcomes are identical, including scores."""
    problems = compare_outcomes(left, right, context=context)
    if problems:
        raise CorpusSearchError("parity failure:\n  " + "\n  ".join(problems[:10]))
