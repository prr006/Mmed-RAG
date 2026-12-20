"""G-RETR — the NumPy exact-search backend: parity, refusals, stamped provenance.

Two environments, one suite: with numpy importable these tests certify the fast
path against the frozen stdlib reference (identical rank order, scores within
``PARITY_SCORE_ATOL``, identical boundary-tie counts, chunking invariance); with
numpy blocked (as ``test_s4_numpy`` blocks it for the whole suite) they instead
certify the *named refusal* — the backend must report unavailability rather than
degrade or pretend. Both branches assert something real, so no environment can
turn this module into a no-op.
"""

from __future__ import annotations

import random
import tempfile
from pathlib import Path

from m1.retrieval import rank_run as rr
from m1.retrieval.corpus import CorpusSearchError, search
from m1.retrieval.numpy_backend import (
    BACKENDS,
    NumpyBackendUnavailable,
    NumpySearchError,
    assert_parity,
    numpy_available,
    parity_problems,
    search_auto,
    search_numpy,
)
from m1.retrieval.ranking import rank_candidates
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


def _tied_case():
    """One clear winner, everything else tied at 0 — the tie rule's torture test."""
    ids = list(range(10, 30))
    vectors = []
    for position in range(len(ids)):
        row = [0.0, 0.0]
        row[0 if position == 0 else 1] = 1.0
        vectors.append(row)
    queries = [[1.0, 0.0], [0.0, 1.0]]
    return ids, vectors, queries


def _random_case(*, seed: int = 20251219, n: int = 40, q: int = 12, dim: int = 8):
    rng = random.Random(seed)
    ids = list(range(100, 100 + n))
    vectors = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(n)]
    queries = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(q)]
    return ids, vectors, queries


def _expect_refusal(fn, *args, **kwargs) -> Exception:
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - any named refusal counts
        return exc
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not refuse")


def test_backend_names_are_closed_and_default_is_stdlib() -> None:
    assert BACKENDS == ("stdlib", "numpy")
    runner = rr.ChunkedRankRunner.__init__
    assert "backend" in runner.__code__.co_varnames


def test_unavailable_numpy_is_a_named_refusal_not_a_degradation() -> None:
    ids, vectors, queries = _tied_case()
    if numpy_available():
        # with numpy present, availability itself is the assertion here; the
        # refusal path is certified by the module's own guard
        outcome = search_auto(ids, vectors, queries, 5, backend="numpy")
        assert len(outcome.results) == len(queries)
        exc = _expect_refusal(search_auto, ids, vectors, queries, 5, backend="gpu")
        assert "unknown backend" in str(exc)
        return
    exc = _expect_refusal(search_auto, ids, vectors, queries, 5, backend="numpy")
    assert isinstance(exc, NumpyBackendUnavailable), exc
    assert "stdlib backend only" in str(exc)
    # stdlib still works while numpy is absent
    ok = search_auto(ids, vectors, queries, 5, backend="stdlib")
    assert len(ok.results) == len(queries)


def test_numpy_path_refuses_exactly_what_stdlib_refuses() -> None:
    ids, vectors, queries = _tied_case()
    cases = [
        (dict(ids=ids, vectors=vectors, queries=queries, k=0), "k must be >= 1"),
        (dict(ids=ids, vectors=vectors, queries=queries, k=5, metric="l2"), "unknown metric"),
        (dict(ids=[], vectors=[], queries=queries, k=5), "empty corpus"),
        (dict(ids=[1, 1], vectors=[[1.0, 0.0], [0.0, 1.0]], queries=queries, k=1), "duplicate ids"),
        (dict(ids=ids, vectors=vectors, queries=queries, k=len(ids) + 1), "exceeds"),
        (dict(ids=ids, vectors=[[0.0, 0.0]] + vectors[1:], queries=queries, k=5), "zeros"),
        (dict(ids=ids, vectors=vectors, queries=queries, k=5, chunk_rows=0), "chunk_rows"),
    ]
    for kwargs, needle in cases:
        stdlib_exc = _expect_refusal(search, **kwargs)
        assert needle.lower() in str(stdlib_exc).lower(), (needle, stdlib_exc)
        if not numpy_available():
            fast_exc = _expect_refusal(search_numpy, **kwargs)
            assert isinstance(fast_exc, NumpyBackendUnavailable)
        else:
            fast_exc = _expect_refusal(search_numpy, **kwargs)
            assert type(fast_exc).__name__ == "NumpySearchError", fast_exc
            assert needle.lower() in str(fast_exc).lower(), (needle, fast_exc)


def test_parity_on_tied_and_degenerate_rankings() -> None:
    if not numpy_available():
        ids, vectors, queries = _tied_case()
        exc = _expect_refusal(search_numpy, ids, vectors, queries, 5)
        assert isinstance(exc, NumpyBackendUnavailable)
        return
    ids, vectors, queries = _tied_case()
    reference = search(ids, vectors, queries, 8)
    fast = search_numpy(ids, vectors, queries, 8)
    assert_parity(reference, fast)
    # the tie rule itself: winner first, then ascending ids at the tie
    top = [row.item_id for row in fast.results[0]]
    assert top[0] == ids[0]
    assert top[1:] == sorted(ids[1:])[:7]
    assert reference.boundary_ties == fast.boundary_ties > 0


def test_parity_on_seeded_random_data_and_chunking_invariance() -> None:
    if not numpy_available():
        ids, vectors, queries = _random_case()
        exc = _expect_refusal(search_numpy, ids, vectors, queries, 10)
        assert isinstance(exc, NumpyBackendUnavailable)
        return
    ids, vectors, queries = _random_case()
    for k in (1, 5, 15):
        reference = search(ids, vectors, queries, k)
        fast = search_numpy(ids, vectors, queries, k)
        problems = parity_problems(reference, fast)
        assert not problems, problems
        assert_parity(reference, fast)

    # chunking cannot change a single rank or score, in either backend
    ref_small = search(ids, vectors, queries, 10, chunk_rows=1)
    ref_big = search(ids, vectors, queries, 10, chunk_rows=7)
    fast_small = search_numpy(ids, vectors, queries, 10, chunk_rows=1)
    fast_big = search_numpy(ids, vectors, queries, 10, chunk_rows=7)
    assert_parity(ref_small, ref_big)
    assert_parity(ref_small, fast_small)
    assert_parity(ref_small, fast_big)

    # exclusions: same kept pool, k still counts returned neighbours
    exclude = {ids[0], ids[3]}
    reference = search(ids, vectors, queries, 10, exclude_ids=exclude)
    fast = search_numpy(ids, vectors, queries, 10, exclude_ids=exclude)
    assert_parity(reference, fast)
    for row in fast.results:
        assert not ({r.item_id for r in row} & exclude)


def test_parity_checker_catches_order_and_score_corruption() -> None:
    """The harness must fail loudly — 'parity passed' cannot mean 'nothing compared'."""
    if not numpy_available():
        return  # certification requires the fast path; refusal branch covered above
    ids, vectors, queries = _random_case(n=20, q=4, dim=4)
    reference = search(ids, vectors, queries, 5)
    fast = search_numpy(ids, vectors, queries, 5)

    # swap two ranks → order problem
    rows = [list(row) for row in fast.results]
    row = rows[0]
    row[0], row[1] = row[1], row[0]
    import dataclasses

    corrupted_order = dataclasses.replace(fast, results=tuple(tuple(r) for r in rows))
    assert any("rank order" in p for p in parity_problems(reference, corrupted_order))

    # drift one score beyond atol → score problem
    drifted_rows = []
    for row in fast.results:
        first = row[0]
        swapped = type(first)(
            item_id=first.item_id, score=first.score + 1e-6, rank=first.rank
        )
        drifted_rows.append((swapped,) + tuple(row[1:]))
    corrupted_scores = dataclasses.replace(fast, results=tuple(drifted_rows))
    assert any("score drift" in p for p in parity_problems(reference, corrupted_scores))

    try:
        assert_parity(reference, corrupted_order)
    except NumpySearchError as exc:
        assert "parity failure" in str(exc)
    else:
        raise AssertionError("a rank-order corruption passed parity")


def test_runner_stamps_backend_and_refuses_mixed_resume() -> None:
    plan = rr.RankingPlan(
        track="P1",
        corpus_ids=tuple(range(10, 30)),
        query_ids=tuple(range(100_000, 100_004)),
        corpus_artifact_sha256="e" * 64,
        corpus_fingerprint=rr.plan_fingerprint(range(10, 30)),
        query_fingerprint=rr.plan_fingerprint(range(100_000, 100_004)),
        config_digest="f" * 64,
        k_store=rr.K_STORE,
        chunk_queries=2,
    )
    corpus_rows = fx.unit_rows(len(plan.corpus_ids), 8)
    query_rows = fx.unit_rows(len(plan.query_ids), 8)
    corpus = dict(zip(plan.corpus_ids, corpus_rows))
    queries = dict(zip(plan.query_ids, query_rows))

    # unknown backend name refuses at construction
    with tempfile.TemporaryDirectory() as tmp:
        try:
            rr.ChunkedRankRunner(
                Path(tmp), plan, corpus_vectors=corpus, query_vectors=queries,
                backend="magic",
            )
        except rr.RankRunError as exc:
            assert "unknown backend" in str(exc)
        else:
            raise AssertionError("an unknown backend name was accepted")

    with tempfile.TemporaryDirectory() as tmp:
        runner = rr.ChunkedRankRunner(
            Path(tmp), plan, corpus_vectors=corpus, query_vectors=queries
        )
        assert runner.backend == "stdlib"
        runner.run()
        meta_path = Path(tmp) / rr.SHARD_DIR / "shard-00000.meta.json"
        assert '"backend": "stdlib"' in meta_path.read_text(encoding="utf-8")

        # a resume with a different backend is refused before any shard is read
        mixed = rr.ChunkedRankRunner(
            Path(tmp), plan, corpus_vectors=corpus, query_vectors=queries,
            backend="numpy",
        )
        try:
            mixed.shards()
        except rr.RankRunError as exc:
            assert "refusing to mix backends" in str(exc)
        else:
            raise AssertionError("a mixed-backend resume was accepted")

    # finalised meta carries the backend that produced it
    with tempfile.TemporaryDirectory() as tmp:
        runner = rr.ChunkedRankRunner(
            Path(tmp), plan, corpus_vectors=corpus, query_vectors=queries
        )
        runner.run()
        payload = runner.finalize()
        assert payload["backend"] == "stdlib"


def test_numpy_runner_end_to_end_matches_stdlib_bytes() -> None:
    """Same plan, same vectors: numpy-backed shards must equal stdlib shards."""
    if not numpy_available():
        return  # refusal branch is certified above; this needs the fast path
    plan = rr.RankingPlan(
        track="P1",
        corpus_ids=tuple(range(10, 40)),
        query_ids=tuple(range(100_000, 100_006)),
        corpus_artifact_sha256="e" * 64,
        corpus_fingerprint=rr.plan_fingerprint(range(10, 40)),
        query_fingerprint=rr.plan_fingerprint(range(100_000, 100_006)),
        config_digest="f" * 64,
        k_store=rr.K_STORE,
        chunk_queries=3,
    )
    rng = random.Random(7)
    corpus = {i: [rng.uniform(-1, 1) for _ in range(8)] for i in plan.corpus_ids}
    queries = {i: [rng.uniform(-1, 1) for _ in range(8)] for i in plan.query_ids}

    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        stdlib_runner = rr.ChunkedRankRunner(
            Path(a), plan, corpus_vectors=corpus, query_vectors=queries
        )
        stdlib_runner.run()
        stdlib_payload = stdlib_runner.finalize()

        numpy_runner = rr.ChunkedRankRunner(
            Path(b), plan, corpus_vectors=corpus, query_vectors=queries, backend="numpy"
        )
        numpy_runner.run()
        numpy_payload = numpy_runner.finalize()

        assert numpy_payload["backend"] == "numpy"
        assert stdlib_payload["backend"] == "stdlib"

        # identical rank order for every query; scores may drift in the last bits
        stdlib_rankings, _ = rr.load_rankings(Path(a) / rr.RANKINGS_JSONL)
        numpy_rankings, _ = rr.load_rankings(Path(b) / rr.RANKINGS_JSONL)
        assert set(stdlib_rankings) == set(numpy_rankings)
        for query_id, stdlib_row in stdlib_rankings.items():
            numpy_row = numpy_rankings[query_id]
            assert [i for i, _ in stdlib_row] == [i for i, _ in numpy_row], query_id
            for (_, left), (_, right) in zip(stdlib_row, numpy_row):
                assert abs(left - right) <= 1e-12, (query_id, left, right)

        # the ranking rule itself, independent of either backend
        ids, scores = [i for i in plan.corpus_ids], [0.5] * len(plan.corpus_ids)
        assert [r.item_id for r in rank_candidates(ids, scores)] == sorted(ids)
