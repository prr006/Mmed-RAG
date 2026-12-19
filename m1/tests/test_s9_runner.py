"""S9 gate — the runner and its safeguards (G-FREEZE: unlock control).

Every test here is an attempt to do something the protocol forbids, or a check that
the sanctioned path still works. The refusals must be journalled, and must leave the
ledger untouched — a refused run that still appends a record would be worse than no
runner at all.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from m1 import config
from m1.eval.manifest import ManifestError, RunLedger
from m1.experiment.runner import (
    ExperimentRunner,
    Journal,
    RunFailed,
    RunRequest,
    SafeguardError,
)
from m1.tests import s8_fixtures as fx

GATE = "G-FREEZE"

FROZEN = "f" * 64


def build(*, frozen: str | None = FROZEN, with_path: bool = False):
    """A sealed ledger, a runner, and (optionally) a file-backed journal."""
    ledger = RunLedger()
    if with_path:
        tmp = tempfile.TemporaryDirectory()
        journal = Journal(path=Path(tmp.name) / "journal.jsonl", clock=lambda: 1000.0)
        runner = ExperimentRunner(ledger, journal=journal, frozen_config_digest=frozen)
        return ledger, runner, journal, tmp
    journal = Journal(clock=lambda: 1000.0)
    runner = ExperimentRunner(ledger, journal=journal, frozen_config_digest=frozen)
    return ledger, runner, journal


def train(fold: int = 0, *, config_digest: str | None = FROZEN, uses_labels: bool = False) -> RunRequest:
    return RunRequest(
        stage="cv_train", arm="A1", fold=fold, config_digest=config_digest, uses_labels=uses_labels
    )


def _fill_folds(ledger: RunLedger, runner: ExperimentRunner, count: int = 5) -> None:
    for fold in range(count):
        runner.run(train(fold), lambda f=fold: fx.cv_manifest(f))


# --------------------------------------------------------------------------- #
# The sanctioned path
# --------------------------------------------------------------------------- #
def test_fold_zero_runs_and_is_recorded() -> None:
    ledger, runner, journal = build()
    manifest = runner.run(train(0), lambda: fx.cv_manifest(0))
    assert manifest.fold == 0
    assert ledger.folds_trained() == {0}
    assert journal.statuses() == ["ok"]
    assert journal.entries[0].seq == 1


def test_refit_proceeds_once_all_folds_are_done() -> None:
    ledger, runner, journal = build()
    _fill_folds(ledger, runner)
    request = RunRequest(stage="refit", arm="A1", fold=None, config_digest=FROZEN)
    runner.run(request, fx.refit_manifest)
    assert ledger.stages().count("refit") == 1
    assert journal.statuses() == ["ok"] * 6


def test_test_evaluation_unlocks_once_with_the_frozen_gamma() -> None:
    ledger, runner, journal = build()
    _fill_folds(ledger, runner)
    freeze = fx.sample_freeze()
    ledger.set_freeze(freeze)
    request = RunRequest(
        stage="test_eval", arm="A1", fold=None, config_digest=FROZEN, freeze_digest=freeze.digest
    )
    runner.run(request, lambda: fx.test_eval_manifest(freeze.digest))
    assert len(ledger.test_evaluations()) == 1
    assert journal.entries[-1].status == "ok"


# --------------------------------------------------------------------------- #
# Ordering refusals
# --------------------------------------------------------------------------- #
def test_fold_order_cannot_be_jumped() -> None:
    ledger, runner, journal = build()
    try:
        runner.run(train(2), lambda: fx.cv_manifest(2))
    except SafeguardError as exc:
        assert any("must complete before" in r for r in exc.reasons)
    else:
        raise AssertionError("fold 2 ran before folds 0 and 1")
    assert ledger.entries == []
    assert journal.entries[-1].status == "refused"
    assert journal.entries[-1].seq == 1


def test_a_completed_fold_cannot_be_rerun() -> None:
    ledger, runner, journal = build()
    runner.run(train(0), lambda: fx.cv_manifest(0))
    try:
        runner.run(train(0), lambda: fx.cv_manifest(0))
    except SafeguardError as exc:
        assert any("already been trained" in r for r in exc.reasons)
    else:
        raise AssertionError("fold 0 ran twice")
    assert len(ledger.entries) == 1


def test_refit_before_all_folds_is_refused() -> None:
    ledger, runner, _ = build()
    _fill_folds(ledger, runner, count=3)
    request = RunRequest(stage="refit", arm="A1", fold=None, config_digest=FROZEN)
    try:
        runner.run(request, fx.refit_manifest)
    except SafeguardError as exc:
        assert any("requires all 5 folds" in r for r in exc.reasons)
        assert len(ledger.entries) == 3
        return
    raise AssertionError("refit ran with only three folds")


# --------------------------------------------------------------------------- #
# Unlock refusals (D12/D24/K02)
# --------------------------------------------------------------------------- #
def test_test_eval_before_the_freeze_is_refused() -> None:
    ledger, runner, journal = build()
    _fill_folds(ledger, runner)
    request = RunRequest(stage="test_eval", arm="A1", fold=None, config_digest=FROZEN, freeze_digest="0" * 64)
    try:
        runner.run(request, lambda: fx.test_eval_manifest("0" * 64))
    except SafeguardError as exc:
        assert any("not been frozen" in r for r in exc.reasons)
    else:
        raise AssertionError("the test set opened without a freeze")
    assert ledger.test_evaluations() == []
    assert journal.entries[-1].status == "refused"


def test_a_second_unlock_under_the_same_freeze_is_refused() -> None:
    ledger, runner, journal = build()
    _fill_folds(ledger, runner)
    freeze = fx.sample_freeze()
    ledger.set_freeze(freeze)
    unlock = RunRequest(
        stage="test_eval", arm="A1", fold=None, config_digest=FROZEN, freeze_digest=freeze.digest
    )
    runner.run(unlock, lambda: fx.test_eval_manifest(freeze.digest))
    try:
        runner.run(unlock, lambda: fx.test_eval_manifest(freeze.digest))
    except SafeguardError as exc:
        assert any("once per frozen configuration" in r for r in exc.reasons)
    else:
        raise AssertionError("the test set was opened twice under one freeze")
    assert len(ledger.test_evaluations()) == 1
    assert journal.statuses() == ["ok"] * 6 + ["refused"]


def test_test_eval_must_name_the_frozen_digest() -> None:
    ledger, runner, _ = build()
    _fill_folds(ledger, runner)
    freeze = fx.sample_freeze()
    ledger.set_freeze(freeze)

    missing = RunRequest(stage="test_eval", arm="A1", fold=None, config_digest=FROZEN, freeze_digest=None)
    try:
        runner.run(missing, lambda: fx.test_eval_manifest(freeze.digest))
    except SafeguardError as exc:
        assert any("must name the freeze digest" in r for r in exc.reasons)
    else:
        raise AssertionError("test_eval ran without naming a freeze digest")

    wrong = RunRequest(
        stage="test_eval", arm="A1", fold=None, config_digest=FROZEN, freeze_digest="a" * 64
    )
    try:
        runner.run(wrong, lambda: fx.test_eval_manifest(freeze.digest))
    except SafeguardError as exc:
        assert any("is not the frozen one" in r for r in exc.reasons)
        return
    raise AssertionError("test_eval ran against an unknown freeze digest")


# --------------------------------------------------------------------------- #
# Frozen configuration, label firewall, manifest honesty
# --------------------------------------------------------------------------- #
def test_configuration_digest_is_enforced() -> None:
    ledger, runner, _ = build()
    try:
        runner.run(train(0, config_digest=None), lambda: fx.cv_manifest(0))
    except SafeguardError as exc:
        assert any("no config digest" in r for r in exc.reasons)
    else:
        raise AssertionError("a run without a config digest was allowed")
    try:
        runner.run(train(0, config_digest="e" * 64), lambda: fx.cv_manifest(0))
    except SafeguardError as exc:
        assert any("does not match the frozen configuration" in r for r in exc.reasons)
    else:
        raise AssertionError("a run under a different config digest was allowed")
    assert ledger.entries == []


def test_training_may_not_declare_label_use() -> None:
    """D31 condition (b): labels belong to the pre-registered evaluation only."""
    ledger, runner, _ = build()
    try:
        runner.run(train(0, uses_labels=True), lambda: fx.cv_manifest(0))
    except SafeguardError as exc:
        assert any("must be label-free" in r for r in exc.reasons)
        assert ledger.entries == []
        return
    raise AssertionError("a training run declaring label use was allowed")


def test_evaluation_may_use_labels() -> None:
    ledger, runner, _ = build()
    _fill_folds(ledger, runner)
    freeze = fx.sample_freeze()
    ledger.set_freeze(freeze)
    request = RunRequest(
        stage="test_eval",
        arm="A1",
        fold=None,
        config_digest=FROZEN,
        freeze_digest=freeze.digest,
        uses_labels=True,
    )
    runner.run(request, lambda: fx.test_eval_manifest(freeze.digest))
    assert len(ledger.test_evaluations()) == 1


def test_an_invalid_manifest_is_rejected_after_the_run() -> None:
    ledger, runner, journal = build()
    try:
        runner.run(train(0), lambda: fx.cv_manifest(lr=1e-3, effective_negatives=512))
    except ManifestError as exc:
        assert any("linear-scaling" in v for v in exc.violations)
    else:
        raise AssertionError("an invalid manifest was recorded")
    assert ledger.entries == []
    assert journal.entries[-1].status == "failed"


def test_a_manifest_that_misdescribes_the_request_is_rejected() -> None:
    ledger, runner, journal = build()
    try:
        # authorised as fold-0 training, returns a test-eval manifest
        runner.run(train(0), lambda: fx.test_eval_manifest(None))
    except ManifestError as exc:
        assert any("manifest claims stage" in v for v in exc.violations)
    else:
        raise AssertionError("a lying manifest was accepted")
    assert ledger.entries == []
    assert journal.entries[-1].status == "failed"


def test_execute_returning_a_non_manifest_is_rejected() -> None:
    ledger, runner, journal = build()
    try:
        runner.run(train(0), lambda: {"stage": "cv_train"})
    except ManifestError as exc:
        assert any("must return a RunManifest" in v for v in exc.violations)
        assert journal.entries[-1].status == "failed"
        return
    raise AssertionError("a dict was accepted in place of a manifest")


# --------------------------------------------------------------------------- #
# Failures are recorded, not swallowed
# --------------------------------------------------------------------------- #
def test_a_crashing_run_is_journalled_and_records_nothing() -> None:
    ledger, runner, journal = build()

    def boom():
        raise RuntimeError("CUDA out of memory")

    try:
        runner.run(train(0), boom)
    except RunFailed as exc:
        assert "RuntimeError" in str(exc)
    else:
        raise AssertionError("an exception during the run was swallowed")
    assert ledger.entries == []
    failed = journal.entries[-1]
    assert failed.status == "failed"
    assert any("CUDA out of memory" in reason for reason in failed.reasons)


def test_refused_runs_never_touch_the_ledger() -> None:
    ledger, runner, journal = build()
    for request in (
        train(1),
        train(4),
        RunRequest(stage="refit", arm="A1", fold=None, config_digest=FROZEN),
        RunRequest(stage="test_eval", arm="A1", fold=None, config_digest=FROZEN, freeze_digest="0" * 64),
    ):
        try:
            runner.run(request, lambda: fx.cv_manifest(0))
        except (SafeguardError, ManifestError):
            pass
    assert ledger.entries == []
    assert set(journal.statuses()) == {"refused"}


# --------------------------------------------------------------------------- #
# The seal: the ledger cannot be written behind the runner's back
# --------------------------------------------------------------------------- #
def test_direct_ledger_writes_are_sealed_after_binding() -> None:
    ledger, runner, _ = build()
    try:
        ledger.record(fx.cv_manifest(0))
    except ManifestError as exc:
        assert any("disabled once a runner is bound" in v for v in exc.violations)
        assert ledger.entries == []
        return
    raise AssertionError("the ledger accepted a write that bypassed the runner")


def test_a_second_runner_cannot_bind() -> None:
    ledger, runner, _ = build()
    try:
        ExperimentRunner(ledger, journal=Journal(clock=lambda: 1000.0))
    except ManifestError as exc:
        assert any("already bound" in v for v in exc.violations)
        return
    raise AssertionError("two runners shared one ledger")


def test_break_glass_is_still_available_before_binding() -> None:
    """A bare ledger keeps working: S8's suites and offline repair must not be blocked."""
    ledger = RunLedger()
    ledger.record(fx.cv_manifest(0))
    assert ledger.folds_trained() == {0}


# --------------------------------------------------------------------------- #
# Journal and state
# --------------------------------------------------------------------------- #
def test_journal_persists_and_reloads() -> None:
    ledger, runner, journal, tmp = build(with_path=True)
    try:
        runner.run(train(0), lambda: fx.cv_manifest(0))
        try:
            runner.run(train(4), lambda: fx.cv_manifest(4))
        except SafeguardError:
            pass
        rows = Journal.read(journal.path)
    finally:
        tmp.cleanup()
    assert [row["status"] for row in rows] == ["ok", "refused"]
    assert rows[0]["at"] == 1000.0
    assert rows[1]["reasons"], "a refusal must say why"
    assert json.loads(json.dumps(rows[0])) == rows[0]


def test_state_snapshot_describes_the_experiment() -> None:
    ledger, runner, _ = build()
    snapshot = runner.state()
    assert snapshot["stages"] == [] and snapshot["folds"] == []
    assert snapshot["missing_folds"] == list(range(config.N_FOLDS))
    assert snapshot["freeze_digest"] is None and snapshot["test_unlocks"] == 0

    _fill_folds(ledger, runner, count=2)
    freeze = fx.sample_freeze()
    ledger.set_freeze(freeze)
    snapshot = runner.state()
    assert snapshot["folds"] == [0, 1]
    assert snapshot["missing_folds"] == [2, 3, 4]
    assert snapshot["freeze_digest"] == freeze.digest
    assert len(snapshot["journal"]) == 2
