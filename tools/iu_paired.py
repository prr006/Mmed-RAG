"""IU-Xray paired image→report retrieval evaluator CLI (WP-β2).

Operator-supplied vectors only: this tool loads IU canonical records from
the annotation tree, the train-corpus report vectors and test-image
vectors from JSON files keyed by study id / image ref, and the
alignment-pool study ids (excluded + guarded), then runs the dedicated
evaluator in ``m1.experiment.iu_paired``. It never computes embeddings,
never reads VQA answers, and never touches images on disk.

Refusals exit 2 with the reason on stderr (same discipline as
``tools/generic_dataset.py``); success prints the summary JSON and, with
``--out``, the artifact paths + sha256 digests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from m1.dataset import DatasetError, IUxrayAdapter  # noqa: E402
from m1.experiment.iu_paired import (  # noqa: E402
    MODES,
    IuPairedError,
    evaluate_iu_paired,
    write_iu_paired_artifacts,
)


def _load_vectors(path: Path, *, side: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read {side} vectors file {path}: {exc}") from None
    if not isinstance(payload, dict):
        raise SystemExit(f"{side} vectors file {path} must be a JSON object keyed by id/ref")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations-root", required=True, type=Path,
                        help="upstream data/ tree with IU-Xray annotations")
    parser.add_argument("--text-vectors", required=True, type=Path,
                        help="JSON {train_study_id: [floats]} report embeddings")
    parser.add_argument("--image-vectors", required=True, type=Path,
                        help="JSON {image_ref: [floats]} test image embeddings")
    parser.add_argument("--encoder-id", required=True,
                        help="caller-declared encoder identity (provenance, never guessed)")
    parser.add_argument("--modes", default=",".join(MODES),
                        help=f"comma-separated aggregation modes (default: {','.join(MODES)})")
    parser.add_argument("--expected-dim", type=int, default=None,
                        help="vector dimension (default: inferred + enforced consistent)")
    parser.add_argument("--out", type=Path, default=None,
                        help="optional artifact directory (summary + per-query JSONL)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing artifacts in --out (default: refuse)")
    args = parser.parse_args(argv)

    adapter = IUxrayAdapter()
    try:
        records = adapter.load_canonical_records(args.annotations_root)
        _pool, _accounting = adapter.load_alignment_pool(args.annotations_root)
    except DatasetError as exc:
        print(f"record load failed: {exc}", file=sys.stderr)
        return 2
    alignment_ids = {row.study_key for row in _pool}

    text_vectors = _load_vectors(args.text_vectors, side="text")
    image_vectors = _load_vectors(args.image_vectors, side="image")
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())

    try:
        result = evaluate_iu_paired(
            records,
            text_vectors=text_vectors,
            image_vectors=image_vectors,
            encoder_id=args.encoder_id,
            modes=modes,
            expected_dim=args.expected_dim,
            alignment_study_ids=alignment_ids,
        )
        artifacts = None
        if args.out is not None:
            artifacts = write_iu_paired_artifacts(result, args.out, force=args.force)
    except IuPairedError as exc:
        print(f"paired evaluation refused: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result.summary, indent=2, sort_keys=True))
    if artifacts is not None:
        print(f"summary_sha256={artifacts['summary_sha256']}")
        print(f"per_query_sha256={artifacts['per_query_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
