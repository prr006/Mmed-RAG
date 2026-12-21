"""S5-core gate — FAISS-versus-stdlib parity harness (G-INDEX, second half prepared).

FAISS is not installed, so the harness is certified against deliberately broken
backends instead. Each mutant reproduces one realistic way a backend can be wrong;
the harness must catch every one of them. A parity harness that has never rejected
anything is not evidence.
"""

from __future__ import annotations

import contextlib
import math
import random
import sys

from m1.retrieval.backends import (
    PARITY_SCORE_ATOL,
    PARITY_TIE_TOL,
    BackendUnavailable,
    FaissBackend,
    StdlibBackend,
    assert_parity,
    compare_topk,
    faiss_available,
)
from m1.retrieval.index import ExactIndex
from m1.retrieval.ranking import Ranked

GATE = "G-INDEX"


# --------------------------------------------------------------------------- #
# Fixtures and mutants
# --------------------------------------------------------------------------- #
def _base() -> tuple[StdlibBackend, list[list[float]]]:
    rng = random.Random(31)
    vectors = [[rng.uniform(-1, 1) for _ in range(5)] for _ in range(40)]
    backend = StdlibBackend(ExactIndex(list(range(40)), vectors))
    queries = [[rng.uniform(-1, 1) for _ in range(5)] for _ in range(8)]
    return backend, queries


class _Wrapper:
    def __init__(self, backend: StdlibBackend) -> None:
        self.backend = backend

    def search(self, query, k):
        return self.backend.search(query, k)


class NoiseBackend(_Wrapper):
    """Reports a score 1e-3 too high — far beyond fp32 noise."""

    def search(self, query, k):
        rows = self.backend.search(query, k)
        rows[0] = Ranked(rows[0].item_id, rows[0].score + 1e-3, rows[0].rank)
        return rows


class FarSwapBackend(_Wrapper):
    """Swaps two neighbours that are clearly not tied."""

    def search(self, query, k):
        rows = self.backend.search(query, k)
        if len(rows) < 2:
            return rows
        order = [1, 0] + list(range(2, len(rows)))
        return [Ranked(rows[i].item_id, rows[i].score, rank + 1) for rank, i in enumerate(order)]


class ShortBackend(_Wrapper):
    def search(self, query, k):
        return self.backend.search(query, k)[:-1]


class DuplicateBackend(_Wrapper):
    def search(self, query, k):
        rows = self.backend.search(query, k)
        return [rows[0], rows[0]] + rows[2:]


class WrongIdBackend(_Wrapper):
    """Correct scores attached to the wrong ids — the case a naive harness excuses."""

    def search(self, query, k):
        return [Ranked(row.item_id + 1000, row.score, row.rank) for row in self.backend.search(query, k)]


class RaisingBackend(_Wrapper):
    def search(self, query, k):
        raise RuntimeError("backend exploded")


class TiePairBackend:
    """Base for the near-tie case: two identical vectors, ids 3 and 7."""

    def __init__(self, index: ExactIndex) -> None:
        self.index = index

    def search(self, query, k):
        return self.index.search(query, k)


class NearTieSwapBackend(TiePairBackend):
    """Swaps two candidates the reference itself considers tied."""

    def search(self, query, k):
        rows = self.index.search(query, k)
        return [Ranked(rows[1].item_id, rows[1].score, 1), Ranked(rows[0].item_id, rows[0].score, 2)]


# --------------------------------------------------------------------------- #
# The harness must pass what is genuinely equivalent
# --------------------------------------------------------------------------- #
def test_identity_is_strictly_identical() -> None:
    backend, queries = _base()
    result = compare_topk(backend, backend, queries, 5)
    assert result.ok and result.strict_ok
    assert result.max_score_delta == 0.0
    assert result.strict_count == result.query_count == len(queries)
    assert "PASS" in result.summary()


def test_independently_built_index_passes_strictly() -> None:
    """Same data, different insertion order: fp64 + fsum makes this bit-identical."""
    rng = random.Random(37)
    ids = list(range(60))
    vectors = [[rng.uniform(-1, 1) for _ in range(6)] for _ in ids]
    left = StdlibBackend(ExactIndex(ids, vectors))

    order = ids[:]
    rng.shuffle(order)
    right = StdlibBackend(ExactIndex(order, [vectors[i] for i in order]))

    queries = [[rng.uniform(-1, 1) for _ in range(6)] for _ in range(5)]
    result = compare_topk(left, right, queries, 5)
    assert result.ok and result.strict_ok, result.summary()


def test_near_tie_swap_is_tolerated_but_not_strict() -> None:
    index = ExactIndex([3, 7], [[1.0, 0.0], [1.0, 0.0]])
    reference = TiePairBackend(index)
    result = compare_topk(reference, NearTieSwapBackend(index), [[1.0, 0.0]], 2)
    assert result.ok, result.summary()
    assert not result.strict_ok
    assert result.tie_count == 1 and result.fail_count == 0


# --------------------------------------------------------------------------- #
# The harness must reject every realistic defect
# --------------------------------------------------------------------------- #
def test_score_noise_is_rejected() -> None:
    backend, queries = _base()
    result = compare_topk(backend, NoiseBackend(backend), queries, 5)
    assert not result.ok
    assert result.max_score_delta > PARITY_SCORE_ATOL
    assert any("atol" in v.reason for v in result.verdicts if v.status == "fail")


def test_well_separated_swap_is_rejected() -> None:
    backend, queries = _base()
    result = compare_topk(backend, FarSwapBackend(backend), queries, 5)
    assert not result.ok
    assert any("tie_tol" in v.reason for v in result.verdicts if v.status == "fail")


def test_truncated_result_is_rejected() -> None:
    backend, queries = _base()
    result = compare_topk(backend, ShortBackend(backend), queries, 5)
    assert not result.ok
    assert any("returned 4 of 5" in v.reason for v in result.verdicts)


def test_duplicate_ids_are_rejected() -> None:
    backend, queries = _base()
    result = compare_topk(backend, DuplicateBackend(backend), queries, 5)
    assert not result.ok
    assert any("duplicate" in v.reason for v in result.verdicts)


def test_wrong_ids_are_rejected_even_with_perfect_scores() -> None:
    """The subtle one: identical scores, shifted ids. Must not pass as a 'tie'."""
    backend, queries = _base()
    result = compare_topk(backend, WrongIdBackend(backend), queries, 5)
    assert not result.ok
    assert any("id sets" in v.reason for v in result.verdicts)


def test_backend_that_raises_is_a_failure_not_a_crash() -> None:
    backend, queries = _base()
    result = compare_topk(backend, RaisingBackend(backend), queries, 5)
    assert not result.ok
    assert all("raised" in v.reason for v in result.verdicts)


def test_assert_parity_raises_with_a_usable_message() -> None:
    backend, queries = _base()
    try:
        assert_parity(backend, NoiseBackend(backend), queries, 5, label="faiss")
    except AssertionError as exc:
        message = str(exc)
        assert "faiss" in message and "failed parity" in message
        return
    raise AssertionError("assert_parity accepted a noisy backend")


def test_compare_rejects_nonsense_k() -> None:
    backend, queries = _base()
    for bad_k in (0, -3):
        try:
            compare_topk(backend, backend, queries, bad_k)
        except BackendUnavailable:
            continue
        raise AssertionError(f"k={bad_k} accepted")


def test_tolerances_are_ordered_sensibly() -> None:
    assert 0 < PARITY_SCORE_ATOL < PARITY_TIE_TOL


# --------------------------------------------------------------------------- #
# The FAISS adapter: unavailable → named refusal; available → parity oracle.
# Both outcomes are asserted for real; absence is *simulated* (sys.modules
# blocker) so the refusal path is deterministic on every machine instead of
# depending on — and failing in — whichever environment runs the suite.
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _blocked(*names: str):
    """Make ``names`` behave exactly as if not installed, then restore."""
    saved = {n: sys.modules.pop(n) for n in list(sys.modules)
             if any(n == name or n.startswith(name + ".") for name in names)}
    for name in names:
        sys.modules[name] = None  # type: ignore[assignment]
    try:
        yield
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_faiss_is_reported_unavailable() -> None:
    with _blocked("faiss", "numpy"):
        assert faiss_available() is False


def test_faiss_backend_fails_with_an_actionable_message() -> None:
    if not faiss_available():
        try:
            FaissBackend([1], [[1.0, 0.0]], dim=2)
        except BackendUnavailable as exc:
            message = str(exc)
            assert "numpy" in message and "faiss" in message
            assert "pip install" in message, "the error must say how to enable the backend"
            return
        raise AssertionError("FaissBackend constructed without faiss installed")
    # faiss importable here: certify the real adapter against the stdlib
    # oracle (unit-norm queries, since FaissBackend normalises the corpus
    # only — raw queries would scale every score by ‖q‖). The previous
    # version asserted construction must fail, i.e. failed on any machine
    # where faiss was actually installed.
    rng = random.Random(41)
    ids = list(range(20))
    vectors = [[rng.uniform(-1, 1) for _ in range(5)] for _ in ids]
    queries = []
    for _ in range(4):
        raw = [rng.uniform(-1, 1) for _ in range(5)]
        norm = math.sqrt(sum(v * v for v in raw))
        queries.append([v / norm for v in raw])
    result = compare_topk(
        StdlibBackend(ExactIndex(ids, vectors)),
        FaissBackend(ids, vectors, dim=5),
        queries,
        5,
    )
    assert result.ok, result.summary()
