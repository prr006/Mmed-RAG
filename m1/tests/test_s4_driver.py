"""G-RETR — the driver's enforced order of operations (S4.4).

The driver is the only component that sequences ranking, freezing, labelling, scoring
and recording. Its tests use synthetic fixtures so the sequence runs without an
artefact, plus one production-shaped provenance block so the record builder is checked
against the real validator rather than a stand-in.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from m1 import config
from m1.data.schema import M1Error
from m1.eval.retrieval import Pair
from m1.experiment import s4_driver as drv
from m1.experiment.retrieval_run import RetrievalLedger
from m1.retrieval import rank_run as rr
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"



def _bundle(tmp: str):
    """A minimal production-shaped bundle at the 7,000/1,000/2,000 split."""
    from m1.embedding import bundle as bmod

    rows = fx.unit_rows(9, config.EMBED_DIM)
    spec, _info = fx.artifact(Path(tmp), rows)
    recs = fx.parse_records(fx.records_rows(4, 2, 3))
    return bmod.build_bundle(
        image_spec=spec,
        record_rows=fx.records_rows(4, 2, 3),
        csv_rows=fx.csv_rows(recs),
        records_path="/derived/records.csv",
        records_sha256="a" * 64,
        checkpoint_identifier="RN50-CC12M",
        checkpoint_sha256="b" * 64,
        checkpoint_verified=False,
    )


def _plan(track: str, *, corpus: int = 20, queries: int = 6, chunk: int = 3) -> rr.RankingPlan:
    return rr.RankingPlan(
        track=track,
        corpus_ids=tuple(range(10, 10 + corpus)),
        query_ids=tuple(range(100_000, 100_000 + queries)),
        corpus_artifact_sha256="e" * 64,
        corpus_fingerprint=rr.plan_fingerprint(range(10, 10 + corpus)),
        query_fingerprint=rr.plan_fingerprint(range(100_000, 100_000 + queries)),
        config_digest="f" * 64,
        k_store=rr.K_STORE,
        chunk_queries=chunk,
    )


def _inputs(plan: rr.RankingPlan):
    corpus_rows = fx.unit_rows(len(plan.corpus_ids), 8)
    query_rows = fx.unit_rows(len(plan.query_ids), 8)
    return dict(zip(plan.corpus_ids, corpus_rows)), dict(zip(plan.query_ids, query_rows))


def _independent_p1_vectors(plan: rr.RankingPlan):
    """Corpus/query vectors with a *known* ranking, independent of any pair choice.

    Every query is [1, 0, …]; corpus id at plan position 0 is [1, 0, …] (cosine 1)
    and every other corpus row is [0, 1, 0, …] (cosine 0, ties broken by ascending
    id). The stored top-15 is therefore exactly the first 15 corpus ids in plan
    order, and any pair naming a corpus id beyond that is a guaranteed miss —
    which is what makes the relevance fixture independent of the ranking output.
    """
    dim = 8
    corpus: dict[int, list[float]] = {}
    for position, item in enumerate(plan.corpus_ids):
        row = [0.0] * dim
        row[0 if position == 0 else 1] = 1.0
        corpus[item] = row
    queries = {q: [1.0] + [0.0] * (dim - 1) for q in plan.query_ids}
    return corpus, queries


def test_p1_track_runs_rank_score_end_to_end() -> None:
    """Rank → finalise → load → score with an independent relevance fixture.

    The pairs are derived from the *plan*, never from the ranking output: query 0
    is paired with corpus position 0 (rank 1), query 1 with corpus position 3
    (rank 4), and query 2 with corpus position 17 — beyond the stored top-15, a
    guaranteed miss that must score 0 without raising.
    """
    plan = _plan("P1", corpus=20, queries=3, chunk=3)
    corpus, queries = _independent_p1_vectors(plan)
    pairs = [
        Pair(query=str(plan.query_ids[0]), document=str(plan.corpus_ids[0])),   # rank 1
        Pair(query=str(plan.query_ids[1]), document=str(plan.corpus_ids[3])),   # rank 4
        Pair(query=str(plan.query_ids[2]), document=str(plan.corpus_ids[17])),  # absent
    ]
    with tempfile.TemporaryDirectory() as tmp:
        driver = drv.S4Driver(plan=plan, directory=Path(tmp))
        result = driver.rank(corpus_vectors=corpus, query_vectors=queries)
        assert result["state"] == "complete"

        rankings, _meta = driver.load()
        summary = driver.score_p1({str(k): v for k, v in rankings.items()}, pairs)
        assert summary["claim_scope"] == "frozen_alignment"
        assert summary["pairs"] == 3
        assert summary["n_queries"] == 3, "the miss stays in the denominator"
        assert set(summary["endpoints"]) == {"recall@1", "recall@5", "recall@10", "mrr@10"}
        # hand computation over ranks 1, 4, absent:
        assert summary["endpoints"]["recall@1"] == 1 / 3
        assert summary["endpoints"]["recall@5"] == 2 / 3
        assert summary["endpoints"]["recall@10"] == 2 / 3
        expected_mrr = (1.0 + 1 / 4 + 0.0) / 3
        assert abs(summary["endpoints"]["mrr@10"] - expected_mrr) < 1e-12
        assert summary["rank_distribution"]["beyond10"] == 1
        assert summary["diagnostics"]
        assert not set(summary["diagnostics"]) & set(summary["endpoints"])


def test_score_p1_rejects_coverage_and_pairing_defects() -> None:
    """score_p1 refuses missing/extra ranking rows and broken pair mappings."""
    plan = _plan("P1", corpus=20, queries=3, chunk=3)
    corpus, queries = _independent_p1_vectors(plan)
    with tempfile.TemporaryDirectory() as tmp:
        driver = drv.S4Driver(plan=plan, directory=Path(tmp))
        driver.rank(corpus_vectors=corpus, query_vectors=queries)
        rankings, _meta = driver.load()
        pairs = [
            Pair(query=str(plan.query_ids[0]), document=str(plan.corpus_ids[0])),
            Pair(query=str(plan.query_ids[1]), document=str(plan.corpus_ids[1])),
            Pair(query=str(plan.query_ids[2]), document=str(plan.corpus_ids[2])),
        ]

        # missing ranking row
        short = {k: v for k, v in rankings.items() if k != str(plan.query_ids[2])}
        try:
            driver.score_p1(short, pairs)
        except drv.DriverError as exc:
            assert "no stored ranking" in str(exc)
        else:
            raise AssertionError("a missing ranking query scored without complaint")

        # extra ranking row
        extra = dict(rankings)
        extra["999999"] = [(0, 1.0)]
        try:
            driver.score_p1(extra, pairs)
        except drv.DriverError as exc:
            assert "not in the plan" in str(exc)
        else:
            raise AssertionError("an extra ranking query scored without complaint")

        # duplicate pair for one query, none for another
        broken = [pairs[0], pairs[0], pairs[2]]
        try:
            driver.score_p1(rankings, broken)
        except drv.DriverError as exc:
            assert "more than one pair" in str(exc) or "have no pair" in str(exc)
        else:
            raise AssertionError("a duplicated pair scored without complaint")

        # document outside the planned corpus
        stray = [pairs[0], pairs[1], Pair(query=str(plan.query_ids[2]), document="424242")]
        try:
            driver.score_p1(rankings, stray)
        except drv.DriverError as exc:
            assert "not in the planned corpus" in str(exc)
        else:
            raise AssertionError("an out-of-corpus document scored without complaint")

        # non-canonical / non-numeric pair id
        bad_id = [pairs[0], pairs[1], Pair(query=str(plan.query_ids[2]), document="007")]
        try:
            driver.score_p1(rankings, bad_id)
        except drv.DriverError as exc:
            assert "canonical" in str(exc)
        else:
            raise AssertionError("a non-canonical id scored without complaint")

        # expected_pairs pins the production row count
        try:
            driver.score_p1(rankings, pairs, expected_pairs=7000)
        except drv.DriverError as exc:
            assert "expected 7000 pairs" in str(exc)
        else:
            raise AssertionError("a row-count mismatch scored without complaint")

        # exact pair set still scores cleanly (the positive control)
        ok = driver.score_p1(rankings, pairs, expected_pairs=3)
        assert ok["pairs"] == 3


def test_score_p2_rejects_coverage_defects() -> None:
    """P2 scoring refuses queries that do not match the plan exactly."""
    plan = _plan("P2", corpus=20, queries=6)
    corpus, queries = _inputs(plan)
    with tempfile.TemporaryDirectory() as tmp:
        driver = drv.S4Driver(plan=plan, directory=Path(tmp))
        driver.rank(corpus_vectors=corpus, query_vectors=queries)
        rankings, _meta = driver.load()

        corpus_labels = {item: (1 if item % 2 else 0) for item in plan.corpus_ids}
        test_labels = {str(q): 1 for q in plan.query_ids}

        # missing query from the queries list
        try:
            driver.score_p2(
                rankings,
                corpus_labels=corpus_labels,
                test_labels=test_labels,
                queries=[str(q) for q in plan.query_ids][:-1],
            )
        except drv.DriverError as exc:
            assert "do not match the plan" in str(exc)
        else:
            raise AssertionError("a shortened query list scored without complaint")

        # missing test label for a planned query
        try:
            driver.score_p2(
                rankings,
                corpus_labels=corpus_labels,
                test_labels={str(plan.query_ids[0]): 1},
                queries=[str(q) for q in plan.query_ids],
            )
        except drv.DriverError as exc:
            assert "no test label" in str(exc)
        else:
            raise AssertionError("a missing test label raised KeyError instead of DriverError")


def test_p2_track_scores_frozen_auroc() -> None:
    """P2 joins a frozen fraction to the test label; the digest is part of the summary."""
    plan = _plan("P2", corpus=20, queries=6)
    corpus, queries = _inputs(plan)
    with tempfile.TemporaryDirectory() as tmp:
        driver = drv.S4Driver(plan=plan, directory=Path(tmp))
        driver.rank(corpus_vectors=corpus, query_vectors=queries)
        rankings, _meta = driver.load()

        corpus_labels = {item: (1 if item % 2 else 0) for item in plan.corpus_ids}
        test_labels = {str(q): (1 if i % 2 else 0) for i, q in enumerate(plan.query_ids)}
        summary = driver.score_p2(
            rankings,
            corpus_labels=corpus_labels,
            test_labels=test_labels,
            queries=[str(q) for q in plan.query_ids],
        )
        assert summary["claim_scope"] == "knn_confirmatory"
        assert 0.0 <= summary["auroc"] <= 1.0
        assert sum(summary["fraction_histogram"].values()) == len(plan.query_ids)
        assert len(summary["frozen_ranking_digest"]) == 64


def test_driver_refuses_the_wrong_track() -> None:
    """Scoring a P1 plan as P2 (or the reverse) is an error, not an empty summary."""
    with tempfile.TemporaryDirectory() as tmp:
        p1 = drv.S4Driver(plan=_plan("P1"), directory=Path(tmp) / "p1")
        try:
            p1.score_p2({}, corpus_labels={}, test_labels={}, queries=[])
        except drv.DriverError as exc:
            assert "P1" in str(exc)
        else:
            raise AssertionError("a P1 plan produced a P2 summary")

        p2 = drv.S4Driver(plan=_plan("P2"), directory=Path(tmp) / "p2")
        try:
            p2.score_p1({}, [])
        except drv.DriverError as exc:
            assert "P2" in str(exc)
        else:
            raise AssertionError("a P2 plan produced a P1 summary")


def test_partial_run_is_reported_as_partial() -> None:
    """A run stopped by the shard cap reports partial coverage and writes no ranking file."""
    plan = _plan("P1", queries=9, chunk=3)
    corpus, queries = _inputs(plan)
    with tempfile.TemporaryDirectory() as tmp:
        driver = drv.S4Driver(plan=plan, directory=Path(tmp))
        result = driver.rank(corpus_vectors=corpus, query_vectors=queries, max_shards=1)
        assert result["state"] == "partial"
        assert not (Path(tmp) / rr.RANKINGS_JSONL).exists()


def test_production_record_validates_and_lands_in_ledger() -> None:
    """A production-shaped provenance block builds a record the validator accepts."""
    with tempfile.TemporaryDirectory() as tmp:
        provenance = {
            "image_emb": fx.payload_ref(10_000),
            "records": {"path": "/derived/records.csv", "file_sha256": "c" * 64, "count": 10_000},
            "checkpoint": {"identifier": "RN50-CC12M", "sha256": "d" * 64, "verified": True},
            "tokenizer_identifier": "hf-hub:thaottn/OpenCLIP-resnet50-CC12M",
            "tokenizer_context_length": config.TEXT_CONTEXT_LEN,
            "text_emb": fx.payload_ref(config.TEXT_COUNT, name="text_embeddings.npy", digest="9" * 64),
        }
        plan = _plan("P1", corpus=config.TEXT_COUNT, queries=config.TEXT_COUNT)
        ledger = RetrievalLedger()
        driver = drv.S4Driver(plan=plan, directory=Path(tmp) / "run", ledger=ledger)

        record = driver.build_record(
            summary={},
            provenance=provenance,
            claim_scope="frozen_alignment",
            arm="A",
            outputs={
                "per_query_jsonl": "/run/per_query.jsonl",
                "per_query_sha256": "1" * 64,
                "summary_json": "/run/summary.json",
                "summary_sha256": "2" * 64,
            },
            code_sha="3" * 40,
            config_digest=drv.config_digest(),
            wall_clock_s=1.5,
            peak_rss_mb=64.0,
            boundary_tie_count=0,
        )
        assert record.k_max == config.RETR_KMAX, "the record carries the approved retrieval depth"
        assert record.text_emb is not None and record.text_emb.count == config.TEXT_COUNT
        assert record.query_split == config.TRAIN
        replay = ledger.records()
        assert len(replay) == 1 and replay[0].run_id == record.run_id
        assert replay[0].claim_scope == "frozen_alignment"


def test_p1_record_without_text_payload_is_refused() -> None:
    """P1 needs the text side; a missing text payload stops the record, not the report."""
    with tempfile.TemporaryDirectory() as tmp:
        provenance = _bundle(tmp).provenance()
        driver = drv.S4Driver(plan=_plan("P1"), directory=Path(tmp) / "run")
        try:
            driver.build_record(
                summary={},
                provenance=provenance,
                claim_scope="frozen_alignment",
                arm="A",
                outputs={
                    "per_query_jsonl": "/run/per_query.jsonl",
                    "per_query_sha256": "1" * 64,
                    "summary_json": "/run/summary.json",
                    "summary_sha256": "2" * 64,
                },
                code_sha="3" * 40,
                config_digest=drv.config_digest(),
            )
        except drv.DriverError as exc:
            assert "text payload" in str(exc)
        else:
            raise AssertionError("a P1 record was built without a text payload")


def test_record_rejects_an_out_of_scope_claim() -> None:
    """The closed allowlist is enforced at build time too (D33)."""
    with tempfile.TemporaryDirectory() as tmp:
        provenance = _bundle(tmp).provenance()
        provenance["text_emb"] = {
            "path": "/derived/text_embeddings.npy",
            "file_sha256": "9" * 64,
            "count": config.TEXT_COUNT,
            "shape": [config.TEXT_COUNT, config.EMBED_DIM],
            "dtype": "float32",
            "nbytes": config.TEXT_COUNT * config.EMBED_DIM * 4,
        }
        driver = drv.S4Driver(plan=_plan("P1"), directory=Path(tmp) / "run")
        try:
            driver.build_record(
                summary={},
                provenance=provenance,
                claim_scope="internal_smoke",
                arm="A",
                outputs={
                    "per_query_jsonl": "/run/per_query.jsonl",
                    "per_query_sha256": "1" * 64,
                    "summary_json": "/run/summary.json",
                    "summary_sha256": "2" * 64,
                },
                code_sha="3" * 40,
                config_digest=drv.config_digest(),
            )
        except (drv.DriverError, M1Error):
            pass
        else:
            raise AssertionError("an out-of-scope claim produced a record")


def test_config_digest_is_stable() -> None:
    """The config digest is reproducible and 64 hex characters wide."""
    first = drv.config_digest()
    assert first == drv.config_digest()
    assert len(first) == 64 and all(c in "0123456789abcdef" for c in first)
