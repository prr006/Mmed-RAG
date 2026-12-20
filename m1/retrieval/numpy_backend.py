"""Optimized exact top-k on NumPy/BLAS, certified against the stdlib reference.

The stdlib path (:func:`m1.retrieval.corpus.search`) accumulates every score with
``math.fsum`` in float64 and is the frozen reference for confirmatory numbers.
This module is the *fast* path for the same computation: one float64 ``GEMM`` per
query block, then the identical ranking rule
(:func:`m1.retrieval.ranking.rank_candidates` — score descending, id ascending),
so ties are broken by exactly one definition of "tie" in both paths.

Precision is not silently changed: both paths are float64. The only difference is
the order of accumulation inside BLAS versus ``fsum``, so reported scores may
differ in the last few bits (~1e-16 relative). :func:`parity_check` therefore
requires **identical rank order** and scores within a documented absolute
tolerance; anything else is a bug, not rounding.

The backend is opt-in (:class:`ChunkedRankRunner` defaults to ``"stdlib"``), the
chosen backend is stamped into every shard meta and the finalised ranking meta,
and a resume that would mix backends is refused. NumPy itself is imported lazily
inside functions — never at module scope — so ``make m1-verify`` keeps passing on
a machine without it (there the backend reports a named refusal instead).
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from m1.data.schema import M1Error
from m1.retrieval.corpus import METRICS, CorpusSearchError, SearchOutcome
from m1.retrieval.index import l2_norm
from m1.retrieval.ranking import rank_candidates

#: Absolute tolerance for score drift between float64 ``fsum`` and float64 BLAS.
PARITY_SCORE_ATOL = 1e-12

#: The backends a run may name.
BACKENDS: tuple[str, ...] = ("stdlib", "numpy")


class NumpyBackendUnavailable(M1Error):
    """NumPy is not importable here; the fast path cannot run (named refusal)."""


class NumpySearchError(M1Error):
    """The fast path cannot perform the search as asked."""


def numpy_available() -> bool:
    """True when numpy can actually be imported *right now*.

    A plain ``import`` inside ``try`` — not ``find_spec`` — because the suite
    blocks numpy by putting ``None`` in ``sys.modules``, which ``find_spec``
    does not see.
    """
    try:
        import numpy  # noqa: F401
    except Exception:  # noqa: BLE001 - any import failure means "unavailable"
        return False
    return True


def require_numpy() -> object:
    if not numpy_available():
        raise NumpyBackendUnavailable(
            "the numpy exact-search backend needs 'numpy' importable here; it is "
            "not (stdlib backend only). Install numpy on the operator machine to "
            "enable --backend numpy, then run the parity harness before any "
            "result depends on it."
        )
    import numpy

    return numpy


def search_numpy(
    ids: Sequence[int],
    vectors: Sequence[Sequence[float]],
    queries: Sequence[Sequence[float]],
    k: int,
    *,
    exclude_ids: Iterable[int] = frozenset(),
    chunk_rows: int = 64,
    metric: str = "cosine",
) -> SearchOutcome:
    """Exact top-``k`` per query in float64 via BLAS — same semantics as stdlib.

    Validation mirrors :func:`m1.retrieval.corpus.search` exactly: same refusals
    for bad ``k``/``metric``/empty pool/duplicate ids/zero vectors/short results
    (X-C5: never clamp), so a caller cannot tell the backends apart by behaviour.
    """
    np = require_numpy()

    if metric not in METRICS:
        raise NumpySearchError(f"unknown metric {metric!r}; known: {METRICS}")
    if k < 1:
        raise NumpySearchError(f"k must be >= 1, got {k}")
    if chunk_rows < 1:
        raise NumpySearchError(f"chunk_rows must be >= 1, got {chunk_rows}")
    if not ids:
        raise NumpySearchError("cannot search an empty corpus")
    if len(ids) != len(vectors):
        raise NumpySearchError(f"{len(ids)} ids vs {len(vectors)} vectors")
    if len({int(i) for i in ids}) != len(ids):
        raise NumpySearchError("duplicate ids in the corpus")

    corpus_ids = [int(i) for i in ids]
    matrix = np.asarray([list(map(float, row)) for row in vectors], dtype=np.float64)
    if matrix.ndim != 2:
        raise NumpySearchError("corpus vectors are ragged")
    dim = int(matrix.shape[1])
    if dim == 0:
        raise NumpySearchError("corpus vectors are empty")

    norms = np.linalg.norm(matrix, axis=1)
    if metric == "cosine":
        zero = [corpus_ids[i] for i in range(len(corpus_ids)) if norms[i] == 0.0]
        if zero:
            raise NumpySearchError(
                f"corpus vector[{zero[0]}] is all zeros; cosine undefined"
            )
        normalized = matrix / norms[:, None]
    else:
        normalized = matrix

    excluded = {int(i) for i in exclude_ids}
    keep = [i for i, item_id in enumerate(corpus_ids) if item_id not in excluded]
    if not keep:
        raise NumpySearchError("every candidate was excluded")
    if k > len(keep):
        # X-C5: never clamp — same refusal as the stdlib reference.
        raise NumpySearchError(
            f"k={k} exceeds {len(keep)} searchable candidates after exclusions"
        )
    kept_ids = [corpus_ids[i] for i in keep]
    kept = normalized[keep]

    results: list[tuple] = []
    boundary_ties = 0
    query_rows = [list(map(float, q)) for q in queries]
    for start in range(0, len(query_rows), chunk_rows):
        block = np.asarray(query_rows[start : start + chunk_rows], dtype=np.float64)
        if block.ndim != 2 or int(block.shape[1]) != dim:
            raise NumpySearchError(f"query has dim {int(block.shape[-1]) if block.ndim else 0}, expected {dim}")
        if metric == "cosine":
            qnorms = np.linalg.norm(block, axis=1)
            zero_q = [start + i for i in range(len(qnorms)) if qnorms[i] == 0.0]
            if zero_q:
                raise NumpySearchError(
                    f"query[{zero_q[0]}] is all zeros; cosine is undefined"
                )
            block = block / qnorms[:, None]
        scores = block @ kept.T  # float64 GEMM
        for row in scores:
            ranked = rank_candidates(kept_ids, [float(x) for x in row])
            if len(ranked) > k and ranked[k - 1].score == ranked[k].score:
                boundary_ties += 1
            results.append(tuple(ranked[:k]))

    return SearchOutcome(
        results=tuple(results),
        boundary_ties=boundary_ties,
        chunk_rows=int(chunk_rows),
        query_count=len(query_rows),
        corpus_count=len(kept_ids),
    )


def parity_problems(
    reference: SearchOutcome, fast: SearchOutcome, *, atol: float = PARITY_SCORE_ATOL
) -> list[str]:
    """Differences that make the fast path unparitied with the reference.

    Rank **order must be identical** (that is the semantics); scores may drift
    within ``atol`` (that is float64 accumulation order, and nothing else).
    """
    problems: list[str] = []
    if reference.query_count != fast.query_count:
        problems.append(
            f"query counts {reference.query_count} vs {fast.query_count}"
        )
    if len(reference.results) != len(fast.results):
        problems.append(
            f"result rows {len(reference.results)} vs {len(fast.results)}"
        )
        return problems
    for index, (a, b) in enumerate(zip(reference.results, fast.results)):
        ids_a = [row.item_id for row in a]
        ids_b = [row.item_id for row in b]
        if ids_a != ids_b:
            problems.append(
                f"query {index}: rank order differs {ids_a} vs {ids_b}"
            )
            continue
        for left, right in zip(a, b):
            if abs(left.score - right.score) > atol:
                problems.append(
                    f"query {index} item {left.item_id}: score drift "
                    f"{left.score} vs {right.score} > atol {atol}"
                )
    if reference.boundary_ties != fast.boundary_ties:
        problems.append(
            f"boundary ties {reference.boundary_ties} vs {fast.boundary_ties}"
        )
    return problems


def assert_parity(
    reference: SearchOutcome, fast: SearchOutcome, *, atol: float = PARITY_SCORE_ATOL
) -> None:
    """Raise :class:`NumpySearchError` unless the two outcomes agree."""
    problems = parity_problems(reference, fast, atol=atol)
    if problems:
        raise NumpySearchError(
            "parity failure vs stdlib reference:\n  " + "\n  ".join(problems[:10])
        )


def search_auto(
    ids: Sequence[int],
    vectors: Sequence[Sequence[float]],
    queries: Sequence[Sequence[float]],
    k: int,
    *,
    backend: str = "stdlib",
    exclude_ids: Iterable[int] = frozenset(),
    chunk_rows: int = 64,
    metric: str = "cosine",
) -> SearchOutcome:
    """Dispatch to the named backend; unknown names and unavailable numpy refuse."""
    if backend not in BACKENDS:
        raise NumpySearchError(f"unknown backend {backend!r}; known: {BACKENDS}")
    if backend == "numpy":
        return search_numpy(
            ids,
            vectors,
            queries,
            k,
            exclude_ids=exclude_ids,
            chunk_rows=chunk_rows,
            metric=metric,
        )
    from m1.retrieval.corpus import search as stdlib_search

    return stdlib_search(
        ids,
        vectors,
        queries,
        k,
        exclude_ids=exclude_ids,
        chunk_rows=chunk_rows,
        metric=metric,
    )
