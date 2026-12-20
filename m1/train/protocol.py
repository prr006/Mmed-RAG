"""Retriever training protocol: specs, label-free fold pairs, checkpoints, preflight.

This module is the auditable half of training. It encodes four things the
released MMed-RAG methodology and this repo's decision record require:

* **the spec** — batch/lr/epochs default to the approved config (D05/D20/D19);
  any non-default must carry an explicit, recorded ``deviation`` (the same rule
  ``validate_manifest`` enforces on the run record, checked here before a GPU is
  ever touched). The InfoNCE temperature has **no default**: it is not among the
  approved constants, so the operator must state it from the released training
  configuration rather than have the code invent one.
* **fold pairs** — training data for fold *f* comes from
  ``FoldPlan.training_split(f)`` (the label-free ``TrainingSplit``, D31
  condition b) joined to ``gpt4_summary`` by filename. Validation and test
  rows are not merely unused: they are absent from the inputs by construction,
  and :func:`fold_training_pairs` refuses anything that still reaches for them.
  The returned object carries no label field, so
  :func:`m1.eval.partition.assert_label_free` passes for structural reasons.
* **checkpoint integrity** — every checkpoint ships a manifest binding its
  file digest to the spec digest, the fold and the code sha; verification
  recomputes the file digest and refuses drift.
* **preflight** — probes torch/open_clip/PIL/cuda *without importing them at
  module scope*, so this file (and the whole suite) stays stdlib-only (D29).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Mapping, Sequence

from m1 import config
from m1.data.schema import M1Error
from m1.eval.partition import FoldPlan, assert_label_free


class TrainingProtocolError(M1Error):
    """A spec, pair set or checkpoint violates the training protocol."""


# --------------------------------------------------------------------------- #
# the spec
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class TrainSpec:
    """One fold's training configuration, validated before anything runs."""

    fold: int
    temperature: float                      # InfoNCE τ — required, never invented
    batch_size: int = config.BATCH_SIZE     # D05
    lr: float = config.LR                  # A.1.2 / D20
    epochs: int = config.EPOCHS            # D19
    accum_freq: int = 1
    arm: str = "A1"
    seed: int | None = None                 # D21: default FOLD_SEEDS[fold]
    model_id: str = "RN50"
    checkpoint_sha256: str = ""             # base checkpoint, K15
    deviation: str = ""                     # required when non-default

    @property
    def resolved_seed(self) -> int:
        if self.seed is not None:
            return int(self.seed)
        try:
            return int(config.FOLD_SEEDS[self.fold])
        except (IndexError, TypeError):  # invalid fold: validate() reports it first
            return 0

    @property
    def effective_negatives(self) -> int:
        # K04: accumulation is NOT a bigger batch — negatives stay micro-batch.
        return int(self.batch_size)

    def validate(self) -> list[str]:
        """All violations, in one pass (never repair, never default)."""
        v: list[str] = []
        if not isinstance(self.fold, int) or isinstance(self.fold, bool):
            v.append(f"fold must be an int, got {self.fold!r}")
        elif not 0 <= self.fold < config.N_FOLDS:
            v.append(f"fold {self.fold} outside 0..{config.N_FOLDS - 1}")
        if not isinstance(self.temperature, (int, float)) or isinstance(
            self.temperature, bool
        ) or not (math.isfinite(float(self.temperature)) and self.temperature > 0):
            v.append(
                f"temperature must be a finite positive number, got {self.temperature!r} "
                "(it is not an approved constant — supply it from the released "
                "training configuration)"
            )
        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool):
            v.append(f"batch_size must be an int, got {self.batch_size!r}")
        elif self.batch_size not in config.BATCH_FALLBACK:
            v.append(
                f"batch_size {self.batch_size} not in the pre-registered ladder "
                f"{tuple(config.BATCH_FALLBACK)}"
            )
        else:
            expected_lr = config.LR_LINEAR_FALLBACK.get(self.batch_size)
            if expected_lr is not None and not isinstance(self.lr, (int, float)):
                v.append(f"lr must be a number, got {self.lr!r}")
            elif expected_lr is not None and abs(self.lr - expected_lr) > 1e-12:
                v.append(
                    f"lr {self.lr} does not match the linear-scaling table for batch "
                    f"{self.batch_size} ({expected_lr})"
                )
        if not isinstance(self.epochs, int) or isinstance(self.epochs, bool):
            v.append(f"epochs must be an int, got {self.epochs!r}")
        elif self.epochs != config.EPOCHS and not self.deviation:
            v.append(f"epochs {self.epochs} != {config.EPOCHS} without a declared deviation")
        if not isinstance(self.accum_freq, int) or isinstance(self.accum_freq, bool):
            v.append(f"accum_freq must be an int, got {self.accum_freq!r}")
        elif self.accum_freq < 1:
            v.append(f"accum_freq must be >= 1, got {self.accum_freq}")
        if not self.arm:
            v.append("arm is empty")
        if self.seed is not None and (
            not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed <= 0
        ):
            v.append(f"seed must be a positive int, got {self.seed!r}")
        return v

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)} | {
            "resolved_seed": self.resolved_seed,
            "effective_negatives": self.effective_negatives,
        }

    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "TrainSpec":
        known = {f.name for f in fields(cls)}
        extra = sorted(set(payload) - known - {"resolved_seed", "effective_negatives"})
        if extra:
            raise TrainingProtocolError(f"unknown spec field(s): {extra}")
        try:
            return cls(**{k: payload[k] for k in payload if k in known})  # type: ignore[arg-type]
        except TypeError as exc:
            raise TrainingProtocolError(f"spec is incomplete: {exc}") from None


# --------------------------------------------------------------------------- #
# label-free fold pairs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class TrainPairs:
    """What one fold's training loop may see: (image filename, text) and queries."""

    fold: int
    pairs: tuple[tuple[str, str], ...]
    eval_queries: tuple[str, ...]
    fold_plan_digest: str

    @property
    def n_items(self) -> int:
        return len(self.pairs)

    def assert_label_free(self) -> None:
        assert_label_free(self, where=f"training pairs for fold {self.fold}")
        for filename, text in self.pairs:
            if not filename or not text:
                raise TrainingProtocolError("empty filename or text in the training pairs")


def read_training_texts(path: str | Path) -> dict[str, str]:
    """``{filename: gpt4_summary}`` for training rows — the only CSV columns read.

    The glaucoma column (if present) is never copied into the result: the
    mapping this returns is the training path's entire view of the annotations,
    and it contains no label to leak (D31 condition b).
    """
    target = Path(path)
    if not target.is_file():
        raise TrainingProtocolError(f"annotations not found: {target}")
    out: dict[str, str] = {}
    with target.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        needed = {"filename", "use", "gpt4_summary"}
        present = set(reader.fieldnames or [])
        missing = sorted(needed - present)
        if missing:
            raise TrainingProtocolError(
                f"annotations lack required column(s): {missing} (have {sorted(present)})"
            )
        for line_no, row in enumerate(reader, start=2):
            use = (row.get("use") or "").strip()
            if use.lower() not in ("training", "train"):
                continue
            filename = (row.get("filename") or "").strip()
            text = row.get("gpt4_summary") or ""
            if not filename:
                raise TrainingProtocolError(f"line {line_no}: empty filename")
            if filename in out:
                raise TrainingProtocolError(f"line {line_no}: duplicate filename {filename!r}")
            out[filename] = text
    if not out:
        raise TrainingProtocolError("no training rows found — wrong file or `use` values")
    return out


def fold_training_pairs(
    *,
    records: object,
    fold_plan: FoldPlan,
    fold: int,
    training_texts: Mapping[str, str],
) -> TrainPairs:
    """Join the label-free training split to its texts; refuse any leak path.

    ``records`` supplies id→filename (and, as a *check*, the split each filename
    belongs to): every id in the fold's training split must be a **training**
    record — a validation or test filename anywhere in the join is refused by
    name, not merely skipped.
    """
    split = fold_plan.training_split(fold)          # label-free by construction
    text_of = dict(training_texts)

    def name_of(item_id: int) -> str:
        try:
            return str(records.entries[int(item_id)].filename)
        except (IndexError, AttributeError) as exc:
            raise TrainingProtocolError(
                f"fold {fold}: no records entry for item id {item_id}"
            ) from None

    pairs: list[tuple[str, str]] = []
    for item_id in sorted(split.item_ids):
        filename = name_of(item_id)
        split_name = str(records.split_of(filename))
        if split_name != config.TRAIN:
            raise TrainingProtocolError(
                f"fold {fold}: item {item_id} ({filename}) is split {split_name!r} — "
                "only training rows may enter retrieval training (D31)"
            )
        text = text_of.get(filename)
        if not text:
            raise TrainingProtocolError(
                f"fold {fold}: no gpt4_summary for training file {filename!r}"
            )
        pairs.append((filename, text))

    eval_queries = tuple(name_of(i) for i in fold_plan.query_ids(fold))
    for name in eval_queries:
        if str(records.split_of(name)) != config.TRAIN:
            raise TrainingProtocolError(
                f"fold {fold}: query {name!r} is not a training record"
            )
    overlap = set(p for p, _ in pairs) & set(eval_queries)
    if overlap:
        raise TrainingProtocolError(
            f"fold {fold}: {len(overlap)} id(s) appear in both halves, e.g. "
            f"{sorted(overlap)[:3]}"
        )

    result = TrainPairs(
        fold=fold,
        pairs=tuple(pairs),
        eval_queries=eval_queries,
        fold_plan_digest=fold_plan.digest(),
    )
    result.assert_label_free()
    return result


# --------------------------------------------------------------------------- #
# checkpoint integrity
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class CheckpointManifest:
    checkpoint_sha256: str
    spec_digest: str
    fold: int
    code_sha: str
    base_checkpoint_sha256: str
    created_at: float
    n_items: int

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def write_checkpoint_manifest(
    directory: str | Path,
    *,
    checkpoint_path: str | Path,
    spec: TrainSpec,
    code_sha: str,
    n_items: int,
) -> Path:
    """Bind a checkpoint file's digest to the spec; refuse an unhashed file."""
    target = Path(checkpoint_path)
    if not target.is_file():
        raise TrainingProtocolError(f"checkpoint not found: {target}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest = CheckpointManifest(
        checkpoint_sha256=digest,
        spec_digest=spec.digest(),
        fold=spec.fold,
        code_sha=code_sha,
        base_checkpoint_sha256=spec.checkpoint_sha256,
        created_at=time.time(),
        n_items=int(n_items),
    )
    out = Path(directory) / f"{target.name}.manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(
        (json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    return out


def verify_checkpoint_manifest(
    manifest_path: str | Path, *, checkpoint_path: str | Path, spec: TrainSpec | None = None
) -> CheckpointManifest:
    """Recompute the checkpoint digest and re-check the spec binding."""
    path = Path(manifest_path)
    if not path.is_file():
        raise TrainingProtocolError(f"checkpoint manifest not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        manifest = CheckpointManifest(**payload)
    except (json.JSONDecodeError, TypeError) as exc:
        raise TrainingProtocolError(f"{path.name}: unreadable manifest — {exc}") from None
    target = Path(checkpoint_path)
    if not target.is_file():
        raise TrainingProtocolError(f"checkpoint not found: {target}")
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual != manifest.checkpoint_sha256:
        raise TrainingProtocolError(
            f"checkpoint digest {actual[:12]}… != manifested "
            f"{manifest.checkpoint_sha256[:12]}… — the file changed"
        )
    if spec is not None and manifest.spec_digest != spec.digest():
        raise TrainingProtocolError(
            f"manifest binds spec {manifest.spec_digest[:12]}… but the current spec is "
            f"{spec.digest()[:12]}… — wrong config for this checkpoint"
        )
    return manifest


# --------------------------------------------------------------------------- #
# environment preflight (lazy probes; module import stays stdlib)
# --------------------------------------------------------------------------- #
def preflight_training_environment() -> dict:
    """Probe the training stack without importing it at module scope.

    Never raises: an absent dependency is a *reported* fact (the CLI turns it
    into a named refusal), because the suite runs on machines without torch.
    """
    probes: dict[str, dict] = {}

    def probe(name: str, loader) -> None:
        try:
            module = loader()
            detail = getattr(module, "__version__", "importable")
            if name == "cuda" and module is not None:
                detail = (
                    f"available ({module})" if module else "unavailable (CPU only)"
                )
            probes[name] = {"ok": True, "detail": str(detail)}
        except Exception as exc:  # noqa: BLE001 - probe, never crash
            probes[name] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}

    import importlib

    probe("torch", lambda: importlib.import_module("torch"))
    probe("open_clip", lambda: importlib.import_module("open_clip"))
    probe("PIL", lambda: importlib.import_module("PIL"))
    probe("numpy", lambda: importlib.import_module("numpy"))

    def cuda_probe():
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False")
        return torch.cuda.get_device_name(0)

    if probes.get("torch", {}).get("ok"):
        probe("cuda", cuda_probe)
    else:
        probes["cuda"] = {"ok": False, "detail": "torch absent"}

    required = ("torch", "open_clip", "PIL")
    missing = [name for name in required if not probes[name]["ok"]]
    return {
        "ok": not missing,
        "missing": missing,
        "probes": probes,
        "vram_note": (
            "RTX 2050 4 GB: keep the text tower out of VRAM during image fine-tuning; "
            "if OOM at batch 128, drop to 96 then 64 (D20 ladder) and record the deviation"
        ),
    }
