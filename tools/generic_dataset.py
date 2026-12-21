#!/usr/bin/env python3
"""Generic dataset operator mode (WP9) — audit / inspect / run for any
registered dataset, through the WP1–WP7 contracts.

Existing commands are unchanged (``tools/m1_s4.py`` for the frozen P1/P2
workflow, ``tools/audit_dataset.py`` / ``preflight_dataset.py`` for the S1
FairVLMed receipt checks); this tool is the dataset-generic entry point:

    python tools/generic_dataset.py audit   --dataset-id fairvlmed --root <tree>
    python tools/generic_dataset.py inspect --dataset-id fairvlmed --root <tree>
    python tools/generic_dataset.py run     --dataset-id fairvlmed --root <tree> \
        --task P2 --vectors vectors.json --out runs/generic-p2

``run`` loads WP2 canonical records through the adapter, validates the
WP5 binding, loads images through the WP4 provider, ranks with the
spec's settings, scores the WP6 task contract, and writes
``summary.json`` + ``rankings.jsonl`` (spec artifact hints, refusing to
overwrite existing outputs unless ``--force`` is given) carrying WP7
dataset identity. Vectors are operator-supplied frozen embedding-pass
output keyed by canonical record id — this tool never embeds anything.

Exit codes: 0 = ok, 2 = audit failed / run refused, 3 = root unusable.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from m1.dataset import REGISTRY, DatasetError, build_adapter  # noqa: E402
from m1.dataset.compatibility import CompatibilityError  # noqa: E402
from m1.dataset.sources import audit_dataset_sources  # noqa: E402
from m1.eval.tasks import TaskRegistryError, declared_task_contracts  # noqa: E402
from m1.experiment.generic_run import GenericRunError, run_generic_task  # noqa: E402


def _resolve(dataset_id: str):
    try:
        return REGISTRY.get(dataset_id)
    except DatasetError as exc:
        raise SystemExit(f"unknown dataset id {dataset_id!r}: {exc}") from None


def _adapter_for(spec):
    """Registered adapter with the app's decode seams injected when
    available (tools may import app; m1 never does — D21). File-images
    datasets (IU-Xray) take no NPZ seam: they receive the app-layer PIL
    PNG decoder (WP-β1) instead; image loads still refuse by name when no
    decoder/Pillow or no image root is available."""
    if spec.image.container == "file-images":
        # WP-β1: wire the app-layer PIL PNG decoder (lazy PIL import inside
        # app.png_image; absent Pillow refuses by name at decode time).
        try:
            from app import png_image
        except Exception:  # pragma: no cover - app always present in-repo
            return build_adapter(spec.dataset_id)
        return build_adapter(spec.dataset_id, file_decoder=png_image.read_png_rgb)
    try:
        from app import npz_image
    except Exception:  # pragma: no cover - app always present in-repo
        return build_adapter(spec.dataset_id)
    return build_adapter(
        spec.dataset_id, read_image=npz_image.read_image_member
    )


def _audit(spec, root: Path) -> int:
    try:
        receipt = audit_dataset_sources(_adapter_for(spec), root)
    except DatasetError as exc:
        print(f"audit failed for {spec.dataset_id!r}: {exc}", file=sys.stderr)
        return 2
    payload = asdict(receipt)
    payload["ok"] = receipt.ok
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return 0 if receipt.ok else 2


def _inspect(spec, root: Path) -> int:
    print(f"dataset: {spec.dataset_id} (contract v{spec.contract_version})")
    print(f"display: {spec.display_name} | modality: {spec.modality}")
    print(
        f"splits: train={spec.splits.train!r} validation={spec.splits.validation!r} "
        f"test={spec.splits.test!r} reserved={sorted(spec.splits.reserved)!r}"
    )
    for label in spec.labels:
        print(
            f"label: {label.name} kind={label.kind} role={label.role} "
            f"positive={list(label.positive_codes)}"
        )
    try:
        contracts = declared_task_contracts(spec)
    except TaskRegistryError as exc:
        print(f"tasks: <incoherent declaration: {exc}>")
        return 2
    for task in contracts:
        deferred = " (deferred)" if task.deferred else ""
        print(
            f"task: {task.task_id} kind={task.kind} metrics={list(task.metric_names())}"
            f"{deferred}"
        )
    print(f"root: {root} (exists={root.is_dir()})")
    return 0


def _load_vectors(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read vectors file {path}: {exc}") from None
    if not isinstance(payload, dict):
        raise SystemExit("vectors file must be a JSON object keyed by record id")
    return payload


def _run(spec, root: Path, task_id: str, vectors_path: Path, out: Path,
         force: bool = False) -> int:
    adapter = _adapter_for(spec)
    loader = getattr(adapter, "load_canonical_records", None)
    if not callable(loader):
        print(
            f"dataset {spec.dataset_id!r} has no canonical-record loader "
            "registered — add one to its adapter (WP2 bridge) to use run",
            file=sys.stderr,
        )
        return 2
    try:
        records = loader(root)
    except DatasetError as exc:
        print(f"record load failed for {spec.dataset_id!r}: {exc}", file=sys.stderr)
        return 2

    provider = None
    factory = getattr(adapter, "image_provider", None)
    if callable(factory):
        try:
            provider = factory()
        except DatasetError as exc:
            # e.g. an adapter whose image root/decoder is unwired refuses
            # by name — exit 2 cleanly instead of crashing mid-run.
            print(
                f"image provider unavailable for {spec.dataset_id!r}: {exc}",
                file=sys.stderr,
            )
            return 2

    vectors = _load_vectors(vectors_path)
    try:
        result = run_generic_task(
            spec,
            records,
            task_id=task_id,
            vectors=vectors,
            image_provider=provider,
            out_dir=out,
            force=force,
        )
    except (GenericRunError, CompatibilityError, TaskRegistryError) as exc:
        print(f"run refused for {spec.dataset_id!r} task {task_id!r}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result.manifest, indent=2, sort_keys=True, default=str))
    print(f"summary_sha256={result.summary_sha256}")
    print(f"rankings_sha256={result.rankings_sha256}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "inspect", "run"):
        p = sub.add_parser(name)
        p.add_argument("--dataset-id", required=True)
        p.add_argument("--root", required=True, type=Path)
    run_parser = sub.choices["run"]
    run_parser.add_argument("--task", required=True)
    run_parser.add_argument("--vectors", required=True, type=Path)
    run_parser.add_argument("--out", required=True, type=Path)
    run_parser.add_argument(
        "--force", action="store_true",
        help="overwrite existing summary/rankings in --out "
             "(default: refuse, preserving existing outputs)",
    )
    args = parser.parse_args(argv)

    spec = _resolve(args.dataset_id)
    if args.root.exists() and not args.root.is_dir():
        print(f"root {args.root} is not a directory", file=sys.stderr)
        return 3
    if args.command == "audit":
        return _audit(spec, args.root)
    if args.command == "inspect":
        return _inspect(spec, args.root)
    return _run(spec, args.root, args.task, args.vectors, args.out, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
