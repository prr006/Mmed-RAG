"""S8 — the K04 run-manifest schema and the experiment state machine.

Why a schema and not a dict of "whatever the script printed": the K04 fields exist
because four specific things went wrong in the paper's reported setup and must be
visible per run — **effective negatives** (accumulation is not a bigger batch),
**peak memory** (4 GB ceiling), **wall clock** (so a 3 h run is not silently a 40 min
run), and **seeds** (no seed shopping, D21).

``validate_manifest`` returns **all** violations rather than raising on the first,
so a broken configuration is diagnosable in one pass. ``RunLedger`` then enforces
the *order* of the protocol: refit needs five completed folds, and the test set
opens only after a verified γ freeze.
"""

from __future__ import annotations

import math
import re
from dataclasses import MISSING, dataclass, field, fields
from typing import Sequence

from m1 import config
from m1.data.schema import M1Error
from m1.eval.gamma import GammaFreeze, verify_freeze

_SHA1 = re.compile(r"^[0-9a-f]{40}$")


class ManifestError(M1Error):
    """A manifest violates the schema, or the ledger refuses the requested stage."""

    def __init__(self, violations: Sequence[str], *, context: str = "manifest") -> None:
        self.violations = list(violations)
        super().__init__(f"{context}: " + "; ".join(self.violations))


@dataclass(frozen=True, slots=True)
class RunManifest:
    stage: str
    arm: str
    fold: int | None
    batch_size: int
    effective_negatives: int
    accum_freq: int
    lr: float
    epochs: int
    steps: int
    n_items: int
    seed: int
    wall_clock_s: float
    s_per_epoch: float
    peak_tensor_mem_mb: float
    peak_device_mem_mb: float
    git_sha: str
    gpu_clock_mhz: float | None = None
    throttle_flags: tuple[str, ...] = ()
    freeze_digest: str | None = None
    contingency: str | None = None
    deviation: str | None = None
    effective_negatives_note: str | None = None

    # ------------------------------------------------------------------ output
    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, payload: dict) -> "RunManifest":
        known = {f.name for f in fields(cls)}
        missing = [
            f.name
            for f in fields(cls)
            if f.name not in payload and f.default is MISSING and f.default_factory is MISSING
        ]
        extra = sorted(set(payload) - known)
        if missing or extra:
            problems = []
            if missing:
                problems.append(f"missing field(s): {sorted(missing)}")
            if extra:
                problems.append(f"unknown field(s): {extra}")
            raise ManifestError(problems, context="from_dict")
        values = dict(payload)
        if values.get("throttle_flags") is not None:
            values["throttle_flags"] = tuple(values["throttle_flags"])
        return cls(**values)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_manifest(manifest: RunManifest) -> list[str]:
    """Every schema and protocol violation in this run record, in one pass."""
    v: list[str] = []
    m = manifest

    if m.stage not in config.STAGES:
        v.append(f"stage {m.stage!r} is not one of {config.STAGES}")
    if not m.arm or not str(m.arm).strip():
        v.append("arm is empty")

    for name in ("batch_size", "effective_negatives", "accum_freq", "epochs", "steps", "n_items", "seed"):
        value = getattr(m, name)
        if not _is_int(value) or value <= 0:
            v.append(f"{name} must be a positive int, got {value!r}")
    for name in ("lr", "wall_clock_s", "s_per_epoch", "peak_tensor_mem_mb", "peak_device_mem_mb"):
        value = getattr(m, name)
        if not _is_finite_number(value):
            v.append(f"{name} must be a finite number, got {value!r}")
    if m.gpu_clock_mhz is not None and not _is_finite_number(m.gpu_clock_mhz):
        v.append(f"gpu_clock_mhz must be finite or None, got {m.gpu_clock_mhz!r}")

    if v:
        # the remaining checks would raise on malformed input
        return v

    # ---- D05/D20: batch ladder and the lr that goes with it -------------------
    if m.batch_size not in config.BATCH_FALLBACK:
        v.append(f"batch_size {m.batch_size} not in the pre-registered ladder {config.BATCH_FALLBACK}")
    elif m.contingency == "D27":
        if abs(m.lr - config.LR_CONTINGENCY) > 1e-12:
            v.append(f"contingency run must use lr {config.LR_CONTINGENCY}, got {m.lr}")
    else:
        expected = config.LR_LINEAR_FALLBACK.get(m.batch_size)
        if expected is not None and abs(m.lr - expected) > 1e-12:
            v.append(
                f"lr {m.lr} does not match the linear-scaling table for batch {m.batch_size} "
                f"({expected}); record a deviation if this is intentional"
            )

    # ---- D19: schedule -------------------------------------------------------
    if m.epochs != config.EPOCHS and not m.deviation:
        v.append(f"epochs {m.epochs} != {config.EPOCHS} without a declared deviation")

    # ---- K04: the accumulation trap ------------------------------------------
    if m.effective_negatives > m.batch_size:
        v.append(
            f"effective_negatives {m.effective_negatives} > batch_size {m.batch_size}: "
            "gradient accumulation does not add InfoNCE negatives"
        )
    if m.accum_freq < 1:
        v.append(f"accum_freq must be >= 1, got {m.accum_freq}")
    if m.accum_freq > 1 and not m.effective_negatives_note:
        v.append("accum_freq > 1 requires effective_negatives_note explaining that negatives stay at the micro-batch")
    if m.accum_freq > 1 and m.effective_negatives == m.batch_size * m.accum_freq:
        v.append("effective_negatives was multiplied by accum_freq — that is the misconception K04 exists to catch")

    # ---- step accounting -----------------------------------------------------
    floor_steps = max(1, m.n_items // m.batch_size) * m.epochs
    ceil_steps = math.ceil(m.n_items / m.batch_size) * m.epochs
    if m.steps not in (floor_steps, ceil_steps):
        v.append(
            f"steps {m.steps} matches neither floor({floor_steps}) nor ceil({ceil_steps}) for "
            f"{m.n_items} items × {m.epochs} epochs at batch {m.batch_size}"
        )

    # ---- timing --------------------------------------------------------------
    if m.wall_clock_s <= 0 or m.s_per_epoch <= 0:
        v.append("wall_clock_s and s_per_epoch must be positive")
    else:
        implied = m.s_per_epoch * m.epochs
        if abs(implied - m.wall_clock_s) > max(5.0, 0.02 * m.wall_clock_s):
            v.append(f"s_per_epoch × epochs = {implied:.1f}s disagrees with wall_clock_s = {m.wall_clock_s:.1f}s")

    # ---- memory --------------------------------------------------------------
    if m.peak_tensor_mem_mb > m.peak_device_mem_mb:
        v.append("peak_tensor_mem_mb exceeds peak_device_mem_mb")
    if m.peak_device_mem_mb > config.VRAM_LIMIT_MB:
        v.append(f"peak_device_mem_mb {m.peak_device_mem_mb:.0f} exceeds the {config.VRAM_LIMIT_MB} MB device limit")

    # ---- provenance ----------------------------------------------------------
    if not _SHA1.match(str(m.git_sha)):
        v.append(f"git_sha {m.git_sha!r} is not a 40-hex commit; a run must be attributable")
    if m.stage == "cv_train":
        if m.fold is None:
            v.append("cv_train requires fold")
        elif not 0 <= m.fold < config.N_FOLDS:
            v.append(f"fold {m.fold} outside 0..{config.N_FOLDS - 1}")
        if m.seed not in config.FOLD_SEEDS:
            v.append(f"seed {m.seed} is not one of the pre-registered fold seeds {config.FOLD_SEEDS}")
    elif m.stage in ("refit", "test_eval"):
        if m.fold is not None:
            v.append(f"{m.stage} runs on all 5 folds' data; fold must be None, got {m.fold}")
    return v


def warnings_for(manifest: RunManifest) -> list[str]:
    """Non-fatal observations the report must carry."""
    out: list[str] = []
    if _is_finite_number(manifest.peak_device_mem_mb) and manifest.peak_device_mem_mb > config.VRAM_WARN_MB:
        out.append(
            f"peak_device_mem_mb {manifest.peak_device_mem_mb:.0f} is above the {config.VRAM_WARN_MB} MB "
            "working budget; expect throttling or a fallback batch"
        )
    if manifest.throttle_flags:
        out.append(f"throttling observed: {list(manifest.throttle_flags)}")
    if manifest.gpu_clock_mhz is None:
        out.append("gpu_clock_mhz not recorded; wall-clock numbers are not comparable across runs")
    return out


# --------------------------------------------------------------------------- #
# Experiment state machine
# --------------------------------------------------------------------------- #
@dataclass
class RunLedger:
    """Ordered record of what has actually been run, with protocol preconditions."""

    entries: list[RunManifest] = field(default_factory=list)
    freeze: GammaFreeze | None = None
    _runner_token: object | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ record
    def bind_runner(self) -> object:
        """Seal the ledger so only the bound runner may append (S9 bypass guard)."""
        if self._runner_token is not None:
            raise ManifestError(["a runner is already bound to this ledger"])
        self._runner_token = object()
        return self._runner_token

    def record(self, manifest: RunManifest, *, token: object | None = None) -> RunManifest:
        if self._runner_token is not None and token is not self._runner_token:
            raise ManifestError(
                ["direct ledger writes are disabled once a runner is bound; go through ExperimentRunner.run()"],
                context="record",
            )
        violations = validate_manifest(manifest)
        if violations:
            raise ManifestError(violations, context=f"refusing to record {manifest.stage}")
        self.entries.append(manifest)
        return manifest

    def set_freeze(self, freeze: GammaFreeze) -> GammaFreeze:
        verify_freeze(freeze)
        if self.freeze is not None and self.freeze.digest != freeze.digest:
            raise ManifestError(
                [f"a different freeze is already recorded ({self.freeze.digest[:12]}…); γ may not be re-tuned (K12)"],
                context="set_freeze",
            )
        self.freeze = freeze
        return freeze

    # ----------------------------------------------------------------- state
    def stages(self) -> list[str]:
        return [e.stage for e in self.entries]

    def folds_trained(self) -> set[int]:
        return {int(e.fold) for e in self.entries if e.stage == "cv_train" and e.fold is not None}

    def missing_folds(self) -> set[int]:
        return set(range(config.N_FOLDS)) - self.folds_trained()

    def test_evaluations(self) -> list[RunManifest]:
        return [e for e in self.entries if e.stage == "test_eval"]

    def check_before(self, stage: str, *, fold: int | None = None, freeze_digest: str | None = None) -> list[str]:
        """Preconditions for running ``stage`` now. Empty list means 'go'."""
        _ = freeze_digest
        v: list[str] = []
        if stage not in config.STAGES:
            return [f"unknown stage {stage!r}"]

        if stage == "cv_train":
            if fold is None:
                return ["cv_train needs a fold index"]
            if fold in self.folds_trained():
                v.append(f"fold {fold} has already been trained; re-running would break the pre-registration")
            pending = {f for f in self.missing_folds() if f < fold}
            if pending:
                v.append(f"folds {sorted(pending)} must complete before fold {fold} (sequential CV)")
            return v

        if stage == "refit":
            missing = self.missing_folds()
            if missing:
                v.append(f"refit requires all {config.N_FOLDS} folds; missing {sorted(missing)}")
            return v

        if stage == "contingency":
            if 0 not in self.folds_trained():
                v.append("the D27 contingency run is only permitted after fold 0 has been evaluated")
            if any(e.contingency == "D27" for e in self.entries):
                v.append("the single D27 contingency run has already been used")
            return v

        if stage == "test_eval":
            missing = self.missing_folds()
            if missing:
                v.append(f"test evaluation requires all folds; missing {sorted(missing)}")
            if self.freeze is None:
                v.append("test evaluation refused: gamma has not been frozen on cross-validation data (D12/K12)")
            for entry in self.test_evaluations():
                if self.freeze is not None and entry.freeze_digest == self.freeze.digest:
                    v.append(
                        f"this freeze ({self.freeze.digest[:12]}…) already has a test evaluation; "
                        "the test set opens once per frozen configuration (K02)"
                    )
                    break
            return v

        return v

    def assert_can_run(self, stage: str, *, fold: int | None = None) -> None:
        violations = self.check_before(stage, fold=fold)
        if violations:
            raise ManifestError(violations, context=f"cannot run {stage}")
