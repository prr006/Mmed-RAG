"""S9-core — the experiment runner: the only door into the protocol.

Design premise
--------------
Every safeguard built in S8 is a **library**. A precondition that lives in a
library binds only the code that calls it, so "the test set opened twice" and "γ was
re-tuned" remain one careless script away. This module is the enforcement point: a
run does not happen unless :meth:`ExperimentRunner.run` agrees to it, and the ledger
is *sealed* so no other code can append a run behind the runner's back.

What is enforced, and where it comes from
-----------------------------------------
================================================  =================================
check                                             source
================================================  =================================
stage ordering, fold sequencing, one-test-unlock  D04/D24, K02
γ frozen before any test evaluation               D12, K12
the frozen configuration digest is the running one  S9 (this module)
retrieval training never receives labels          D31 condition (b)
every run carries a schema-valid manifest         K04
refusals and failures are recorded                 K02 (audit trail)
================================================  =================================

Honest scope: this is *discipline made checkable*, not a security boundary. Anything
that imports ``m1.eval.manifest`` can construct a fresh ``RunLedger`` and bypass all
of it. What the runner guarantees is that the sanctioned path cannot be walked out of
order **and leaves a journal saying what was attempted** — which is what makes an
accidental breach visible in review rather than silent.
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from m1.data.schema import M1Error
from m1.eval.gamma import FreezeError, verify_freeze
from m1.eval.manifest import (
    ManifestError,
    RunLedger,
    RunManifest,
    validate_manifest,
    warnings_for,
)


class SafeguardError(M1Error):
    """A run was refused before it started. ``reasons`` is never empty."""

    def __init__(self, reasons: Sequence[str], *, stage: str = "") -> None:
        self.reasons = list(reasons)
        where = f" {stage}" if stage else ""
        super().__init__(f"refused{where}: " + "; ".join(self.reasons))


class RunFailed(M1Error):
    """The run started and then broke. The journal keeps the reason."""

    def __init__(self, stage: str, cause: BaseException) -> None:
        self.stage = stage
        self.cause = cause
        super().__init__(f"{stage} failed: {type(cause).__name__}: {cause}")


#: Stages whose payload must be label-free (D31 condition b). Gamma selection and
#: evaluation are *not* here: they are the pre-registered label-consuming protocol.
LABEL_FREE_STAGES = frozenset({"cv_train", "refit", "contingency", "embedding"})


@dataclass(frozen=True, slots=True)
class RunRequest:
    """What the caller wants to do. The runner decides whether it may."""

    stage: str
    arm: str
    fold: int | None = None
    config_digest: str | None = None
    freeze_digest: str | None = None
    uses_labels: bool = False


@dataclass(frozen=True, slots=True)
class JournalEntry:
    seq: int
    at: float
    status: str          # "ok" | "refused" | "failed"
    stage: str
    arm: str
    fold: int | None
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    freeze_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "at": self.at,
            "status": self.status,
            "stage": self.stage,
            "arm": self.arm,
            "fold": self.fold,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
            "freeze_digest": self.freeze_digest,
        }


class Journal:
    """Append-only experiment log, optionally mirrored to a JSONL file.

    The clock is injectable so tests get byte-stable output; a wall-clock timestamp
    would otherwise make every fixture different.
    """

    def __init__(self, path: str | Path | None = None, *, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(path) if path is not None else None
        self._clock = clock
        self._entries: list[JournalEntry] = []

    @property
    def entries(self) -> tuple[JournalEntry, ...]:
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def append(
        self,
        *,
        status: str,
        stage: str,
        arm: str,
        fold: int | None,
        reasons: Sequence[str] = (),
        warnings: Sequence[str] = (),
        freeze_digest: str | None = None,
    ) -> JournalEntry:
        entry = JournalEntry(
            seq=len(self._entries) + 1,
            at=self._clock(),
            status=status,
            stage=stage,
            arm=arm,
            fold=fold,
            reasons=tuple(reasons),
            warnings=tuple(warnings),
            freeze_digest=freeze_digest,
        )
        self._entries.append(entry)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry.to_dict(), sort_keys=True) + "\n")
        return entry

    def statuses(self) -> list[str]:
        return [entry.status for entry in self._entries]

    @staticmethod
    def read(path: str | Path) -> list[dict[str, Any]]:
        """Reload a journal written by :class:`Journal` (one JSON object per line)."""
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]


class ExperimentRunner:
    """Guarded executor: preconditions → execute → validate → record → journal."""

    def __init__(
        self,
        ledger: RunLedger,
        *,
        journal: Journal | None = None,
        frozen_config_digest: str | None = None,
    ) -> None:
        self.ledger = ledger
        self.journal = journal if journal is not None else Journal()
        self.frozen_config_digest = frozen_config_digest
        self._token = ledger.bind_runner()

    # ------------------------------------------------------------------ state
    def state(self) -> dict[str, Any]:
        return {
            "stages": self.ledger.stages(),
            "folds": sorted(self.ledger.folds_trained()),
            "missing_folds": sorted(self.ledger.missing_folds()),
            "freeze_digest": self.ledger.freeze.digest if self.ledger.freeze is not None else None,
            "test_unlocks": len(self.ledger.test_evaluations()),
            "journal": [entry.to_dict() for entry in self.journal.entries],
        }

    def check(self, request: RunRequest) -> list[str]:
        """Every reason this request may not proceed. Empty means 'go'."""
        reasons: list[str] = []

        if request.uses_labels and request.stage in LABEL_FREE_STAGES:
            reasons.append(
                f"{request.stage} declared uses_labels=True, but this stage must be label-free "
                "(D31: labels belong to the pre-registered evaluation protocol only)"
            )

        if self.frozen_config_digest is not None:
            if request.config_digest is None:
                reasons.append("no config digest supplied; the run cannot be tied to the frozen configuration")
            elif request.config_digest != self.frozen_config_digest:
                reasons.append(
                    f"config digest {request.config_digest[:12]}… does not match the frozen "
                    f"configuration {self.frozen_config_digest[:12]}…"
                )

        if request.stage == "test_eval":
            freeze = self.ledger.freeze
            if freeze is None:
                reasons.append("test evaluation refused: gamma has not been frozen on CV data (D12/K12)")
            else:
                try:
                    verify_freeze(freeze)
                except FreezeError as exc:
                    reasons.append(f"frozen gamma record is not intact: {exc}")
                if request.freeze_digest is None:
                    reasons.append("test evaluation must name the freeze digest it is evaluating")
                elif request.freeze_digest != freeze.digest:
                    reasons.append(
                        f"freeze digest {request.freeze_digest[:12]}… is not the frozen one "
                        f"({freeze.digest[:12]}…)"
                    )

        reasons.extend(self.ledger.check_before(request.stage, fold=request.fold))
        return reasons

    # -------------------------------------------------------------------- run
    def run(self, request: RunRequest, execute: Callable[[], RunManifest]) -> RunManifest:
        """Execute one stage, or refuse and journal why."""
        reasons = self.check(request)
        if reasons:
            self.journal.append(
                status="refused",
                stage=request.stage,
                arm=request.arm,
                fold=request.fold,
                reasons=reasons,
                freeze_digest=request.freeze_digest,
            )
            raise SafeguardError(reasons, stage=request.stage)

        try:
            manifest = execute()
        except BaseException as exc:  # noqa: BLE001 - the journal must record any failure
            self.journal.append(
                status="failed",
                stage=request.stage,
                arm=request.arm,
                fold=request.fold,
                reasons=[f"{type(exc).__name__}: {exc}", traceback.format_exc(limit=3)],
                freeze_digest=request.freeze_digest,
            )
            raise RunFailed(request.stage, exc) from exc

        if not isinstance(manifest, RunManifest):
            self.journal.append(
                status="failed",
                stage=request.stage,
                arm=request.arm,
                fold=request.fold,
                reasons=[f"execute() returned {type(manifest).__name__}, not a RunManifest"],
            )
            raise ManifestError([f"execute() must return a RunManifest, got {type(manifest).__name__}"])

        # the manifest must describe the request that was authorised
        lies = []
        if manifest.stage != request.stage:
            lies.append(f"manifest claims stage {manifest.stage!r} but {request.stage!r} was authorised")
        if manifest.fold != request.fold:
            lies.append(f"manifest claims fold {manifest.fold!r} but {request.fold!r} was authorised")
        if manifest.arm != request.arm:
            lies.append(f"manifest claims arm {manifest.arm!r} but {request.arm!r} was authorised")
        violations = validate_manifest(manifest) + lies
        if violations:
            self.journal.append(
                status="failed",
                stage=request.stage,
                arm=request.arm,
                fold=request.fold,
                reasons=violations,
            )
            raise ManifestError(violations, context=f"{request.stage} manifest rejected")

        if request.stage == "test_eval":
            freeze = self.ledger.freeze
            assert freeze is not None  # guaranteed by check()
            if manifest.freeze_digest != freeze.digest:
                problem = [
                    f"test_eval manifest records freeze {str(manifest.freeze_digest)[:12]}… "
                    f"but the frozen gamma is {freeze.digest[:12]}…"
                ]
                self.journal.append(
                    status="failed", stage=request.stage, arm=request.arm, fold=request.fold, reasons=problem
                )
                raise ManifestError(problem, context="test_eval freeze mismatch")

        self.ledger.record(manifest, token=self._token)
        self.journal.append(
            status="ok",
            stage=request.stage,
            arm=request.arm,
            fold=request.fold,
            warnings=warnings_for(manifest),
            freeze_digest=manifest.freeze_digest,
        )
        return manifest
