"""S8 gate — K04 run-manifest schema and the experiment state machine (G-TRAIN).

The manifest is the only place where memory, effective negatives, wall clock and
seeds are recorded per run, so its validation is the cheapest possible defence
against the four misconceptions K04 was written for.
"""

from __future__ import annotations

import dataclasses

from m1 import config
from m1.eval.manifest import (
    ManifestError,
    RunLedger,
    RunManifest,
    validate_manifest,
    warnings_for,
)
from m1.tests import s8_fixtures as fx

GATE = "G-TRAIN"


def _violations(**overrides) -> list[str]:
    return validate_manifest(fx.cv_manifest(**overrides))


def test_a_correct_manifest_has_no_violations() -> None:
    assert validate_manifest(fx.cv_manifest()) == []
    assert validate_manifest(fx.refit_manifest()) == []
    assert validate_manifest(fx.test_eval_manifest("d" * 64)) == []


def test_dictionary_round_trip() -> None:
    manifest = fx.cv_manifest()
    payload = manifest.to_dict()
    assert RunManifest.from_dict(payload).to_dict() == payload
    assert "peak_device_mem_mb" in payload and "effective_negatives" in payload


def test_round_trip_rejects_missing_and_unknown_fields() -> None:
    payload = fx.cv_manifest().to_dict()
    incomplete = {k: v for k, v in payload.items() if k != "peak_tensor_mem_mb"}
    try:
        RunManifest.from_dict(incomplete)
    except ManifestError as exc:
        assert "missing field" in str(exc) and "peak_tensor_mem_mb" in str(exc)
    else:
        raise AssertionError("a manifest missing a K04 field was accepted")
    try:
        RunManifest.from_dict(dict(payload, extra_field=1))
    except ManifestError as exc:
        assert "unknown field" in str(exc)
        return
    raise AssertionError("an unknown field was accepted")


# --------------------------------------------------------------------------- #
# Batch ladder and learning rate (D05 / D20)
# --------------------------------------------------------------------------- #
def test_batch_must_come_from_the_pre_registered_ladder() -> None:
    assert any("ladder" in v for v in _violations(batch_size=100))
    assert any("ladder" in v for v in _violations(batch_size=512))


def test_lr_must_follow_the_linear_scaling_table() -> None:
    assert any("linear-scaling" in v for v in _violations(batch_size=96, lr=1e-4))
    assert _violations(batch_size=96, lr=7.5e-5, steps=21240, effective_negatives=96) == []
    assert _violations(batch_size=64, lr=5e-5, steps=31680, effective_negatives=64) == []


def test_d27_contingency_uses_its_own_lr() -> None:
    assert _violations(contingency="D27", lr=2.5e-5) == []
    assert any("contingency" in v for v in _violations(contingency="D27", lr=1e-4))


def test_epoch_budget_needs_a_declared_deviation() -> None:
    assert any("deviation" in v for v in _violations(epochs=90, steps=3960))
    assert _violations(epochs=90, steps=3960, deviation="A3-short-schedule", wall_clock_s=900.0) == []


# --------------------------------------------------------------------------- #
# K04: the accumulation trap
# --------------------------------------------------------------------------- #
def test_effective_negatives_cannot_exceed_the_micro_batch() -> None:
    problems = _violations(effective_negatives=512, accum_freq=4, effective_negatives_note="accum 4x")
    assert any("does not add InfoNCE negatives" in v for v in problems)
    assert any("multiplied by accum_freq" in v for v in problems)


def test_accumulation_needs_an_explicit_note() -> None:
    assert any("effective_negatives_note" in v for v in _violations(accum_freq=4))
    assert _violations(
        accum_freq=4,
        effective_negatives=128,
        effective_negatives_note="accum_freq=4; InfoNCE negatives remain 128 (micro-batch)",
    ) == []


# --------------------------------------------------------------------------- #
# Step accounting and timing
# --------------------------------------------------------------------------- #
def test_steps_must_match_the_item_and_epoch_counts() -> None:
    assert any("steps" in v for v in _violations(steps=12000))
    assert _violations(steps=15480) == []   # floor(5600/128) × 360
    assert _violations(steps=15840) == []   # ceil(5600/128) × 360


def test_timing_must_be_self_consistent() -> None:
    assert any("disagrees" in v for v in _violations(wall_clock_s=600.0))
    assert any("positive" in v for v in _violations(s_per_epoch=0.0))


# --------------------------------------------------------------------------- #
# Memory ceilings
# --------------------------------------------------------------------------- #
def test_memory_ceilings_and_ordering() -> None:
    assert any("exceeds the 4096 MB device limit" in v for v in _violations(peak_device_mem_mb=4400.0))
    assert any("exceeds peak_device" in v for v in _violations(peak_tensor_mem_mb=2700.0))


def test_high_memory_is_a_warning_not_a_violation() -> None:
    manifest = fx.cv_manifest(peak_tensor_mem_mb=3300.0, peak_device_mem_mb=3700.0)
    assert validate_manifest(manifest) == []
    assert any("working budget" in w for w in warnings_for(manifest))


def test_missing_gpu_clock_is_reported_as_a_warning() -> None:
    warnings = warnings_for(fx.cv_manifest())
    assert any("gpu_clock_mhz" in w for w in warnings)


# --------------------------------------------------------------------------- #
# Provenance and type hygiene
# --------------------------------------------------------------------------- #
def test_git_sha_must_be_a_real_commit() -> None:
    assert any("40-hex" in v for v in _violations(git_sha="unknown"))
    assert any("40-hex" in v for v in _violations(git_sha="HEAD"))


def test_fold_and_seed_rules() -> None:
    assert any("requires fold" in v for v in _violations(fold=None))
    assert any("outside 0..4" in v for v in _violations(fold=5))
    assert any("fold seeds" in v for v in _violations(seed=999))
    assert any("fold must be None" in v for v in validate_manifest(fx.refit_manifest(fold=0)))


def test_type_confusion_is_refused() -> None:
    assert any("positive int" in v for v in _violations(batch_size=128.0))
    assert any("positive int" in v for v in _violations(seed=True))
    assert any("finite number" in v for v in _violations(wall_clock_s=float("nan")))


def test_unknown_stage_is_refused() -> None:
    assert any("not one of" in v for v in _violations(stage="finetune"))


# --------------------------------------------------------------------------- #
# State machine
# --------------------------------------------------------------------------- #
def _ledger_with_folds(count: int = 5) -> tuple[RunLedger, RunLedger]:
    ledger = RunLedger()
    for fold in range(count):
        ledger.record(fx.cv_manifest(fold))
    return ledger, ledger


def test_ledger_tracks_completed_folds() -> None:
    ledger, _ = _ledger_with_folds(3)
    assert ledger.folds_trained() == {0, 1, 2}
    assert ledger.missing_folds() == {3, 4}
    assert any("missing" in v for v in ledger.check_before("refit"))


def test_refit_requires_all_five_folds() -> None:
    ledger, _ = _ledger_with_folds(5)
    assert ledger.check_before("refit") == []
    assert ledger.check_before("test_eval") != [], "test must still wait for the freeze"


def test_folds_run_in_order_and_only_once() -> None:
    ledger = RunLedger()
    assert any("must complete before" in v for v in ledger.check_before("cv_train", fold=2))
    ledger.record(fx.cv_manifest(0))
    assert any("already been trained" in v for v in ledger.check_before("cv_train", fold=0))
    assert ledger.check_before("cv_train", fold=1) == []


def test_test_evaluation_needs_a_verified_freeze() -> None:
    ledger, _ = _ledger_with_folds(5)
    assert any("not been frozen" in v for v in ledger.check_before("test_eval"))
    freeze = fx.sample_freeze()
    ledger.set_freeze(freeze)
    assert ledger.check_before("test_eval") == []
    ledger.record(fx.test_eval_manifest(freeze.digest))
    assert any("once per frozen configuration" in v for v in ledger.check_before("test_eval"))


def test_gamma_cannot_be_retuned() -> None:
    ledger, _ = _ledger_with_folds(1)
    first = fx.sample_freeze()
    ledger.set_freeze(first)
    other = fx.sample_freeze(cv_folds=(0, 1))
    try:
        ledger.set_freeze(other)
    except ManifestError as exc:
        assert "may not be re-tuned" in str(exc)
        return
    raise AssertionError("a second, different freeze was accepted")


def test_contingency_run_is_gated_and_single_use() -> None:
    ledger = RunLedger()
    assert any("after fold 0" in v for v in ledger.check_before("contingency"))
    ledger.record(fx.cv_manifest(0))
    assert ledger.check_before("contingency") == []
    ledger.record(fx.cv_manifest(stage="contingency", fold=None, contingency="D27", lr=2.5e-5))
    assert any("already been used" in v for v in ledger.check_before("contingency"))


def test_recording_an_invalid_manifest_is_refused_and_not_appended() -> None:
    ledger = RunLedger()
    try:
        ledger.record(fx.cv_manifest(lr=1e-3))
    except ManifestError as exc:
        assert "refusing to record" in str(exc)
        assert ledger.entries == []
        return
    raise AssertionError("an invalid manifest entered the ledger")


def test_assert_can_run_raises_with_the_reasons() -> None:
    ledger = RunLedger()
    try:
        ledger.assert_can_run("test_eval")
    except ManifestError as exc:
        assert len(exc.violations) >= 2, exc.violations
        return
    raise AssertionError("assert_can_run allowed a test evaluation on an empty ledger")


def test_replace_keeps_manifests_immutable() -> None:
    manifest = fx.cv_manifest()
    changed = dataclasses.replace(manifest, seed=config.FOLD_SEEDS[2])
    assert manifest.seed == config.FOLD_SEEDS[0]
    assert changed.seed != manifest.seed
