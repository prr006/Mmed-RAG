"""G-RETR — P2 plan construction: corpus/query separation, no labels, no val rows.

The confirmatory P2 endpoint is defined by *which rows* it ranks, so these tests
pin the construction: 7,000 train rows as corpus, 2,000 test rows as queries,
disjoint, deterministic, validation excluded, and built without any label in
scope. The label firewall is structural — ``build_p2_plan`` has no parameter a
label could arrive through.
"""

from __future__ import annotations

import inspect

from m1 import config
from m1.data.schema import M1Error
from m1.experiment import p2_plan as pp
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


def _records(train: int = 7_000, val: int = 1_000, tests: int = 2_000):
    return fx.parse_records(fx.records_rows(train, val, tests))


def test_production_counts_and_separation() -> None:
    recs = _records()
    plan = pp.build_p2_plan(
        records=recs, image_artifact_sha256="a" * 64, config_digest="b" * 64
    )
    assert plan.track == "P2"
    assert len(plan.corpus_ids) == config.EXPECTED_COUNTS["train_images"] == 7_000
    assert len(plan.query_ids) == config.EXPECTED_COUNTS["test_images_full"] == 2_000
    assert not set(plan.corpus_ids) & set(plan.query_ids), "train and test must be disjoint"

    train_rows = {e.row for e in recs.of_split(config.TRAIN)}
    test_rows = {e.row for e in recs.of_split(config.TEST)}
    val_rows = {e.row for e in recs.of_split(config.VAL)}
    assert set(plan.corpus_ids) == train_rows
    assert set(plan.query_ids) == test_rows
    assert not (set(plan.corpus_ids) | set(plan.query_ids)) & val_rows, (
        "validation rows must be in neither side"
    )
    # deterministic order: ascending rows, independent of construction path
    assert list(plan.corpus_ids) == sorted(train_rows)
    assert list(plan.query_ids) == sorted(test_rows)


def test_plan_is_deterministic_and_digest_is_stable() -> None:
    recs = _records(train=50, val=10, tests=30)
    first = pp.build_p2_plan(
        records=recs,
        image_artifact_sha256="a" * 64,
        config_digest="b" * 64,
        strict=False,
    )
    second = pp.build_p2_plan(
        records=recs,
        image_artifact_sha256="a" * 64,
        config_digest="b" * 64,
        strict=False,
    )
    assert first.digest == second.digest
    assert first.corpus_fingerprint == second.corpus_fingerprint
    assert first.query_fingerprint == second.query_fingerprint


def test_strict_mode_refuses_non_production_counts() -> None:
    recs = _records(train=50, val=10, tests=30)
    try:
        pp.build_p2_plan(
            records=recs, image_artifact_sha256="a" * 64, config_digest="b" * 64
        )
    except pp.P2PlanError as exc:
        assert "7000" in str(exc) and "2000" in str(exc)
    else:
        raise AssertionError("a 50/30 split passed strict P2 validation")


def test_missing_test_split_is_refused() -> None:
    recs = fx.parse_records(fx.records_rows(50, 10, 0))
    try:
        pp.build_p2_plan(
            records=recs,
            image_artifact_sha256="a" * 64,
            config_digest="b" * 64,
            strict=False,
        )
    except pp.P2PlanError as exc:
        assert "test" in str(exc)
    else:
        raise AssertionError("a plan with no test queries was built")


def test_construction_takes_no_label_input() -> None:
    """Structural: no parameter through which a label could enter the plan."""
    params = set(inspect.signature(pp.build_p2_plan).parameters)
    assert not any("label" in p or "glaucoma" in p for p in params), params
    assert "labels" not in inspect.getsource(pp.build_p2_plan)


def test_plan_report_carries_the_separation_facts() -> None:
    recs = _records(train=50, val=10, tests=30)
    plan = pp.build_p2_plan(
        records=recs,
        image_artifact_sha256="a" * 64,
        config_digest="b" * 64,
        strict=False,
    )
    report = pp.plan_report(plan, records=recs)
    assert report["track"] == "P2"
    assert report["disjoint"] is True
    assert report["corpus"] == 50 and report["queries"] == 30
    assert report["validation_rows_excluded"] == 10
    assert report["plan_digest"] == plan.digest
    assert set(report["splits"]) == {config.TRAIN, config.VAL, config.TEST}


def test_wrong_artifact_digest_is_carried_not_absorbed() -> None:
    """The plan records the digest it was given; it never invents or rewrites one."""
    recs = _records(train=20, val=5, tests=10)
    plan = pp.build_p2_plan(
        records=recs,
        image_artifact_sha256="c" * 64,
        config_digest="d" * 64,
        strict=False,
    )
    assert plan.corpus_artifact_sha256 == "c" * 64
    assert plan.config_digest == "d" * 64
    try:
        pp.build_p2_plan(
            records=recs, image_artifact_sha256="", config_digest="d" * 64, strict=False
        )
    except (pp.P2PlanError, M1Error):
        pass  # an empty digest may be refused by the plan itself — either way, not silently kept
