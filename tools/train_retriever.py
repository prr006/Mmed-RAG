#!/usr/bin/env python3
"""Retriever training entrypoint — S10, the S8-stage twin of `m1_s4 rank`.

Production shape (no Python assembly by hand)::

    # 1. write spec.json: {"spec": {"fold": 0, "temperature": 0.07, ...},
    #                     "records": "...", "annotations": "...",
    #                     "image_root": "...", "work_dir": "...",
    #                     "base_checkpoint": "..."}
    # 2. plan + preflight (safe anywhere, no GPU touched):
    python tools/train_retriever.py --spec spec.json --dry-run
    # 3. execute (operator machine, S3 stack present):
    python tools/train_retriever.py --spec spec.json \
        --authorize "I UNDERSTAND THIS TRAINS A RETRIEVER"

Exit 0 on success, 2 on a named refusal (never a traceback).
Dry-run always works without torch: it validates the spec, builds the label-free
fold pairs and prints the environment preflight as *facts*. Execute requires a
complete training stack, CUDA, a verifiable base checkpoint (K15), and the
authorization phrase — and refuses before touching data if anything is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from m1 import config  # noqa: E402
from m1.data.schema import M1Error  # noqa: E402
from m1.eval import partition as partition_mod  # noqa: E402
from m1.train import protocol as protocol_mod  # noqa: E402

AUTHORIZE_PHRASE = "I UNDERSTAND THIS TRAINS A RETRIEVER"


def _code_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _approved_records_sha() -> str:
    """The §8.2 approved records digest, loaded from the prepare tool (K15)."""
    import importlib.util

    path = ROOT / "tools" / "s4_prepare_p1.py"
    spec = importlib.util.spec_from_file_location("_m1_s4_prepare", path)
    if spec is None or spec.loader is None:
        raise protocol_mod.TrainingProtocolError("cannot load s4_prepare_p1")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module                # before exec (dataclass fix)
    spec.loader.exec_module(module)
    return str(module.APPROVED_RECORDS_SHA256)


def _load_records(path: Path, expected_sha256: str | None):
    """Parse records and verify their digest (K15: expected value, not override)."""
    import hashlib
    import json as _json

    from m1.embedding.alignment import parse_records

    if not path.is_file():
        raise protocol_mod.TrainingProtocolError(f"records not found: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = expected_sha256 or _approved_records_sha()
    if actual.lower() != expected.lower():
        raise protocol_mod.TrainingProtocolError(
            f"records digest {actual[:12]}… != expected {expected[:12]}… (K15: no override)"
        )
    try:
        rows = _json.loads(path.read_text(encoding="utf-8"))
    except _json.JSONDecodeError as exc:
        raise protocol_mod.TrainingProtocolError(
            f"{path.name}: invalid JSON — {exc}"
        ) from None
    if not isinstance(rows, list):
        raise protocol_mod.TrainingProtocolError(
            f"{path.name}: expected a list of records, got {type(rows).__name__}"
        )
    return parse_records(rows)


def _read_spec(path: Path) -> tuple[dict, protocol_mod.TrainSpec]:
    if not path.is_file():
        raise protocol_mod.TrainingProtocolError(f"spec not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise protocol_mod.TrainingProtocolError(f"{path.name}: invalid JSON — {exc}") from None
    if not isinstance(raw, dict) or "spec" not in raw:
        raise protocol_mod.TrainingProtocolError(
            f'{path.name}: expected an object with a "spec" member'
        )
    spec = protocol_mod.TrainSpec.from_dict(raw["spec"])
    return raw, spec


def _partition_labels(annotations: Path, records) -> dict[int, int]:
    """Glaucoma labels for the *partition* only (the sanctioned D31 use).

    They go straight into ``make_folds`` and are never part of any training
    payload — ``TrainingSplit`` / ``TrainPairs`` carry ids and pairs, nothing
    else, and ``assert_label_free`` audits that at the boundary.
    """
    import csv

    labels: dict[int, int] = {}
    with annotations.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        needed = {"filename", "use", "glaucoma"}
        missing = sorted(needed - set(reader.fieldnames or []))
        if missing:
            raise protocol_mod.TrainingProtocolError(
                f"annotations lack column(s) {missing} needed for the fold partition"
            )
        for line_no, row in enumerate(reader, start=2):
            if (row.get("use") or "").strip().lower() not in ("training", "train"):
                continue
            filename = (row.get("filename") or "").strip()
            label_raw = (row.get("glaucoma") or "").strip()
            if not label_raw:
                continue
            row_id = next(
                (
                    entry.row
                    for entry in records.entries
                    if str(entry.filename) == filename
                ),
                None,
            )
            if row_id is None:
                continue
            labels[int(row_id)] = int(label_raw)
    return labels


def cmd_dry_run(raw: dict, spec: protocol_mod.TrainSpec) -> int:
    violations = spec.validate()
    if violations:
        _fail("spec refuses to run: " + "; ".join(violations))
    annotations = Path(raw.get("annotations", ""))
    records_path = Path(raw.get("records", ""))
    records = _load_records(records_path, raw.get("records_sha256"))
    texts = protocol_mod.read_training_texts(annotations)

    train_rows = sorted(int(e.row) for e in records.entries if str(e.split) == config.TRAIN)
    if len(train_rows) < config.N_FOLDS:
        _fail(f"only {len(train_rows)} training rows — need >= {config.N_FOLDS} folds")
    labels = _partition_labels(annotations, records)
    fold_plan = partition_mod.make_folds(
        train_rows,
        labels=labels if config.PARTITION_STRATEGY == "stratified" else None,
    )
    pairs = protocol_mod.fold_training_pairs(
        records=records,
        fold_plan=fold_plan,
        fold=spec.fold,
        training_texts=texts,
    )
    preflight = protocol_mod.preflight_training_environment()
    out = {
        "ok": True,
        "mode": "dry-run",
        "spec": spec.to_dict(),
        "spec_digest": spec.digest(),
        "fold": spec.fold,
        "fold_plan_digest": pairs.fold_plan_digest,
        "n_train_pairs": pairs.n_items,
        "n_eval_queries": len(pairs.eval_queries),
        "preflight": preflight,
        "note": (
            "dry-run never trains; execute on the operator machine with "
            f'--authorize "{AUTHORIZE_PHRASE}"'
        ),
    }
    _emit(out)
    return 0


def cmd_execute(raw: dict, spec: protocol_mod.TrainSpec) -> int:
    violations = spec.validate()
    if violations:
        _fail("spec refuses to run: " + "; ".join(violations))
    if not spec.checkpoint_sha256:
        _fail(
            "spec.checkpoint_sha256 is required to execute — the base checkpoint "
            "must be pinned (K15) before any weights are read"
        )

    records_path = Path(raw.get("records", ""))
    records = _load_records(records_path, raw.get("records_sha256"))
    annotations = Path(raw.get("annotations", ""))
    texts = protocol_mod.read_training_texts(annotations)
    train_rows = sorted(int(e.row) for e in records.entries if str(e.split) == config.TRAIN)
    labels = _partition_labels(annotations, records)
    fold_plan = partition_mod.make_folds(
        train_rows,
        labels=labels if config.PARTITION_STRATEGY == "stratified" else None,
    )
    pairs = protocol_mod.fold_training_pairs(
        records=records, fold_plan=fold_plan, fold=spec.fold, training_texts=texts
    )

    base = raw.get("base_checkpoint")
    if not base or not Path(base).is_file():
        _fail(f"base checkpoint not found: {base!r}")
    actual = hashlib.sha256(Path(base).read_bytes()).hexdigest()
    if actual != spec.checkpoint_sha256:
        _fail(
            f"base checkpoint digest {actual[:12]}… != spec {spec.checkpoint_sha256[:12]}… "
            "(K15) — refusing to load unverified weights"
        )

    preflight = protocol_mod.preflight_training_environment()
    if not preflight["ok"]:
        _fail(
            "training environment incomplete ("
            + ", ".join(preflight["missing"])
            + ") — nothing was trained; run --dry-run on the operator machine first"
        )

    from m1.train.contrastive import ContrastiveTrainer  # lazy: needs torch

    trainer = ContrastiveTrainer(
        spec,
        pairs,
        image_root=raw.get("image_root", ""),
        base_checkpoint=base,
        work_dir=raw.get("work_dir", "runs/train"),
        code_sha=_code_sha(),
    )
    result = trainer.run()
    _emit({"ok": True, "mode": "execute", "result": result})
    return 0


def _fail(message: str) -> None:
    print(f"REFUSED: {message}", file=sys.stderr)
    sys.exit(2)


def _emit(payload: dict) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="spec JSON (spec + run paths)")
    parser.add_argument("--fold", type=int, default=None, help="override spec.fold")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="validate + preflight only")
    mode.add_argument("--execute", action="store_true", help="actually train")
    parser.add_argument(
        "--authorize",
        default="",
        help=f'exact phrase required with --execute: "{AUTHORIZE_PHRASE}"',
    )
    args = parser.parse_args(argv)
    try:
        raw, spec = _read_spec(Path(args.spec))
        if args.fold is not None:
            spec = protocol_mod.TrainSpec.from_dict(spec.to_dict() | {"fold": args.fold})
        if args.dry_run:
            return cmd_dry_run(raw, spec)
        if args.authorize != AUTHORIZE_PHRASE:
            _fail(
                f'--execute requires --authorize "{AUTHORIZE_PHRASE}" — this command '
                "trains and writes checkpoints"
            )
        return cmd_execute(raw, spec)
    except M1Error as exc:
        _fail(str(exc))
    except (TypeError, KeyError, ValueError) as exc:
        _fail(f"bad arguments: {exc}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
