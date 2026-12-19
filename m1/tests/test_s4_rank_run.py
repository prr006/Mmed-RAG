"""G-RETR — resumable ranking runner and the depth proof (S4.2).

Two things are being protected here. First, resumption must be *equivalent* to an
uninterrupted run, and anything partial, corrupted or from a different plan must be
refused rather than merged. Second, the stored depth must actually cover every
approved consumer — which is asserted by comparing truncated and full score lists
through the real adaptive walks, not by trusting a comment.
"""

from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

from m1 import config
from m1.eval import retrieval_metrics as rmetrics
from m1.eval.ndcg import ndcg_at_k
from m1.retrieval import adaptive
from m1.retrieval import rank_run as rr
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"

RNG_SEED = 20251219


def _vectors(count: int, dim: int = 8) -> list[list[float]]:
    return fx.unit_rows(count, dim)


def _plan(
    *, corpus: int = 20, queries: int = 12, chunk: int = 5, k_store: int = rr.K_STORE, track: str = "P1"
) -> rr.RankingPlan:
    return rr.RankingPlan(
        track=track,
        corpus_ids=tuple(range(1000, 1000 + corpus)),
        query_ids=tuple(range(2000, 2000 + queries)),
        corpus_artifact_sha256="c" * 64,
        corpus_fingerprint=rr.plan_fingerprint(range(1000, 1000 + corpus)),
        query_fingerprint=rr.plan_fingerprint(range(2000, 2000 + queries)),
        config_digest="d" * 64,
        k_store=k_store,
        chunk_queries=chunk,
    )


def _inputs(plan: rr.RankingPlan):
    corpus_rows = _vectors(len(plan.corpus_ids))
    query_rows = _vectors(len(plan.query_ids), dim=len(corpus_rows[0]))
    corpus = dict(zip(plan.corpus_ids, corpus_rows))
    queries = dict(zip(plan.query_ids, query_rows))
    return corpus, queries


def _runner(tmp: str, plan: rr.RankingPlan) -> rr.ChunkedRankRunner:
    corpus, queries = _inputs(plan)
    return rr.ChunkedRankRunner(tmp, plan, corpus_vectors=corpus, query_vectors=queries)


def test_resume_matches_uninterrupted_run() -> None:
    """Resuming shard by shard gives byte-identical results to one uninterrupted pass."""
    plan = _plan(chunk=4)
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        uninterrupted = _runner(a, plan)
        status = uninterrupted.run()
        assert status["state"] == "complete"
        meta_one = uninterrupted.finalize()

        interrupted = _runner(b, plan)
        steps = 0
        while interrupted.status()["state"] != "complete":
            interrupted.run(max_shards=1)
            steps += 1
            assert steps < 20, "resume loop did not converge"
        meta_many = interrupted.finalize()

        body_one = (Path(a) / rr.RANKINGS_JSONL).read_bytes()
        body_many = (Path(b) / rr.RANKINGS_JSONL).read_bytes()
        assert body_one == body_many, "a resumed run must be identical to an uninterrupted one"
        assert meta_one["content_sha256"] == meta_many["content_sha256"]
        assert steps > 1, "the interrupted path must actually have taken several steps"


def test_finalize_refuses_partial() -> None:
    """Partial coverage is refused, never written as a result."""
    plan = _plan(chunk=4)
    with tempfile.TemporaryDirectory() as tmp:
        runner = _runner(tmp, plan)
        runner.run(max_shards=1)
        assert runner.status()["state"] == "partial"
        try:
            runner.finalize()
        except rr.RankRunError as exc:
            assert "partial results are never accepted" in str(exc)
        else:
            raise AssertionError("a partial run was finalised")
        assert not (Path(tmp) / rr.RANKINGS_JSONL).exists()


def test_resume_refuses_changed_plan() -> None:
    """Shards from a different plan are refused, not merged."""
    first = _plan(chunk=4)
    second = _plan(chunk=4, queries=12, k_store=rr.K_STORE + 1)
    assert first.digest != second.digest
    with tempfile.TemporaryDirectory() as tmp:
        _runner(tmp, first).run(max_shards=1)
        try:
            _runner(tmp, second).run(max_shards=1)
        except rr.RankRunError as exc:
            assert "does not match this plan" in str(exc)
        else:
            raise AssertionError("shards from two plans were merged")


def test_corrupted_shard_refused() -> None:
    """A tampered shard fails its digest and stops the run."""
    plan = _plan(chunk=4)
    with tempfile.TemporaryDirectory() as tmp:
        runner = _runner(tmp, plan)
        runner.run(max_shards=1)
        shard = next((Path(tmp) / rr.SHARD_DIR).glob("shard-00000.jsonl"))
        shard.write_text(shard.read_text() + '{"q": 0, "bt": false, "r": []}\n', encoding="utf-8")
        try:
            runner.run()
        except rr.RankRunError as exc:
            assert "corrupted shard" in str(exc) or "content digest" in str(exc)
        else:
            raise AssertionError("a corrupted shard was accepted")


def test_gap_in_shards_refused() -> None:
    """A missing shard is a gap, and a gap is refused."""
    plan = _plan(chunk=4)
    with tempfile.TemporaryDirectory() as tmp:
        runner = _runner(tmp, plan)
        runner.run(max_shards=3)
        metas = sorted((Path(tmp) / rr.SHARD_DIR).glob("shard-*.meta.json"))
        assert len(metas) == 3
        metas[1].unlink()
        try:
            runner.run()
        except rr.RankRunError as exc:
            assert "contiguous" in str(exc) or "expected" in str(exc)
        else:
            raise AssertionError("a gap in the shard sequence was accepted")


def test_k_store_covers_every_consumer() -> None:
    """The stored depth is derived from, and at least as deep as, every approved consumer."""
    required = max(
        config.RETR_KMAX, config.K_MAX, max(config.K_MAX_SWEEP), max(config.K_GRID), config.PRIMARY_K
    )
    assert rr.K_STORE >= required
    assert rr.K_STORE == required, "K_STORE should track the deepest consumer exactly"
    try:
        _plan(k_store=required - 1)
    except rr.RankRunError as exc:
        assert "below the depth" in str(exc)
    else:
        raise AssertionError("a plan shallower than the approved depth was accepted")


def test_truncated_depth_is_equivalent_for_every_arm_and_metric() -> None:
    """The depth proof: walks and metrics on a K_STORE prefix equal those on the full list."""
    rng = random.Random(RNG_SEED)
    policies = adaptive.arms(gamma=0.5) + adaptive.arms(gamma=0.05)[:1]
    for trial in range(40):
        length = 60
        raw = sorted((rng.uniform(-0.4, 1.0) for _ in range(length)), reverse=True)
        unique = sorted({round(value, 6) for value in raw}, reverse=True)
        truncated = unique[: rr.K_STORE]
        assert len(truncated) == rr.K_STORE, "fixture must supply a full-depth prefix"

        for k_max in (config.K_MAX, max(config.K_MAX_SWEEP)):
            for policy in policies:
                full = adaptive.select(unique, policy, k_max=k_max)
                cut = adaptive.select(truncated, policy, k_max=k_max)
                assert full.k == cut.k, f"trial {trial}: k differs for {policy.label}"
                assert full.gaps == cut.gaps, f"trial {trial}: gaps differ for {policy.label}"
                assert full.cut_index == cut.cut_index

        # endpoints and diagnostics read at most RETR_KMAX / RETR_DIAG_K positions
        ids_full = list(range(length))
        ranking_full = ids_full
        ranking_cut = ids_full[: rr.K_STORE]
        for k in (1, 5, 10):
            assert rmetrics.rank_of(ranking_full, k - 1) == rmetrics.rank_of(ranking_cut, k - 1)
            assert ndcg_at_k(ranking_full, {0, 3}, k) == ndcg_at_k(ranking_cut, {0, 3}, k)


def test_boundary_tie_is_recorded_per_query() -> None:
    """An exact tie across the k/k+1 cut is flagged on the query that has it."""
    plan = _plan(corpus=20, queries=3, chunk=2)
    corpus = {i: [1.0, 0.0] for i in plan.corpus_ids}  # all identical -> all scores tie
    corpus[plan.corpus_ids[0]] = [1.0, 0.0]
    queries = {q: [1.0, 0.0] for q in plan.query_ids}
    with tempfile.TemporaryDirectory() as tmp:
        runner = rr.ChunkedRankRunner(tmp, plan, corpus_vectors=corpus, query_vectors=queries)
        runner.run()
        meta = runner.finalize()
        assert meta["boundary_ties"] == len(plan.query_ids)
        rows = [json.loads(line) for line in (Path(tmp) / rr.RANKINGS_JSONL).read_text().splitlines()]
        assert all(row["bt"] is True for row in rows)
        assert all(len(row["r"]) == rr.K_STORE for row in rows), "stored width must be exactly K_STORE"


def test_meta_records_plan_and_reload_verifies_digest() -> None:
    """The finalised meta is the audit trail; loading re-checks it."""
    plan = _plan(chunk=6)
    with tempfile.TemporaryDirectory() as tmp:
        runner = _runner(tmp, plan)
        runner.run()
        meta = runner.finalize()
        assert meta["plan_digest"] == plan.digest
        assert meta["queries"] == len(plan.query_ids)
        assert meta["corpus"] == len(plan.corpus_ids)
        assert meta["k_store"] == rr.K_STORE
        assert len(meta["shards"]) == plan.shard_count

        rankings, loaded = rr.load_rankings(Path(tmp) / rr.RANKINGS_JSONL)
        assert len(rankings) == len(plan.query_ids)
        assert loaded["content_sha256"] == meta["content_sha256"]

        (Path(tmp) / rr.RANKINGS_JSONL).write_text("{}\n", encoding="utf-8")
        try:
            rr.load_rankings(Path(tmp) / rr.RANKINGS_JSONL)
        except rr.RankRunError as exc:
            assert "digest" in str(exc)
        else:
            raise AssertionError("a tampered rankings file was loaded")


def test_p1_and_p2_rankings_are_separate_artifacts() -> None:
    """The two tracks never share a ranking file: different plans, different digests."""
    p1 = _plan(track="P1")
    p2 = _plan(track="P2")
    assert p1.digest != p2.digest, "the track must be part of the plan digest"
    assert (p1.corpus_ids, p1.query_ids) == (p2.corpus_ids, p2.query_ids)

    with tempfile.TemporaryDirectory() as tmp:
        _runner(tmp, p1).run(max_shards=1)
        try:
            _runner(tmp, p2).run(max_shards=1)
        except rr.RankRunError as exc:
            assert "does not match this plan" in str(exc)
        else:
            raise AssertionError("a P2 run reused a P1 ranking shard")
