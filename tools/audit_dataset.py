#!/usr/bin/env python3
"""S1 dataset audit — verify an acquired FairVLMed tree against the official CSV.

Read-only. Nothing is extracted, written into the dataset, or uploaded. The only files this
tool creates are its own JSON report and, on request, the resolution document that
supersedes ``audit/split_escalation.md``.

    python tools/audit_dataset.py \\
        --dataset-root  D:\\data\\FairVLMed\\extracted \\
        --annotations   D:\\data\\FairVLMed\\annotations\\data_summary.csv \\
        --image-member slo_fundus.npy --image-shape 664x512 --image-dtype u1 --members 8 \\
        --json audit/s1_dataset_audit.json \\
        --resolution audit/split_escalation.md

Exit codes
    0   every check passed
    2   at least one check failed (the failing names are printed)
    3   the dataset root or annotation CSV is missing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from m1.data.audit import AuditError, audit, render, render_resolution  # noqa: E402
from m1.data.npz import NpzError  # noqa: E402

RESOLUTION_TITLE = "# S1 — split and mapping resolution"
HISTORY_HEADING = "## Historical record — prior escalation (preserved verbatim)"


def previous_escalation(path: Path) -> str | None:
    """The escalation body to carry forward, or ``None`` if there is nothing to preserve.

    Idempotence matters here: re-running the audit must not silently drop an escalation that an
    earlier run preserved. So when the file is already our own resolution, the escalation inside
    its historical section is extracted and carried forward again, rather than treated as absent.
    """
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.lstrip().startswith(RESOLUTION_TITLE):
        return text
    if HISTORY_HEADING not in text:
        return None
    trailing = text.split(HISTORY_HEADING, 1)[1]
    if "```markdown" not in trailing:
        return None
    body = trailing.split("```markdown", 1)[1]
    body = body.rsplit("```", 1)[0] if "```" in body else body
    return body.strip("\n") or None


def parse_counts(text: str | None) -> dict[str, int] | None:
    if not text:
        return None
    counts = {}
    for part in text.split(","):
        name, _, value = part.partition("=")
        counts[name.strip().lower()] = int(value)
    return counts


def parse_shape(text: str | None) -> list[int] | None:
    if not text:
        return None
    return [int(part) for part in text.lower().replace("x", ",").replace(" ", ",").split(",") if part]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", required=True, help="extracted tree (contains Training/Validation/Test)")
    parser.add_argument("--annotations", required=True, help="official data_summary.csv, may live outside the tree")
    parser.add_argument("--image-member", default="slo_fundus.npy", help="the fundus array member (default: slo_fundus.npy)")
    parser.add_argument("--image-shape", default=None, help="expected shape, e.g. 664x512 (default: infer from the data)")
    parser.add_argument("--image-dtype", default=None, help="expected typestr, e.g. u1 (default: infer from the data)")
    parser.add_argument("--members", type=int, default=None, help="expected number of arrays per NPZ (default: infer)")
    parser.add_argument("--label-member", default=None,
                        help="NPZ member holding the glaucoma label (default: accept only a unique 0/1 member)")
    parser.add_argument("--expect-counts", default=None,
                        help="override the 7000/1000/2000 expectation, e.g. training=4,validation=2,test=3")
    parser.add_argument("--limit", type=int, default=None, help="inspect at most N files (sampling; weaker)")
    parser.add_argument("--json", default=None, help="write the full report here")
    parser.add_argument("--resolution", nargs="?", const="audit/split_escalation.md", default=None,
                        help="write the resolution that supersedes the D28 escalation")
    args = parser.parse_args(argv)

    if not Path(args.dataset_root).expanduser().is_dir():
        print(f"dataset root not found: {args.dataset_root}", file=sys.stderr)
        return 3
    if not Path(args.annotations).expanduser().is_file():
        print(f"annotation CSV not found: {args.annotations}", file=sys.stderr)
        return 3

    try:
        report = audit(
            args.dataset_root,
            args.annotations,
            image_member=args.image_member,
            image_shape=parse_shape(args.image_shape),
            image_kind=args.image_dtype,
            expected_members=args.members,
            label_member=args.label_member,
            limit=args.limit,
            expected_counts=parse_counts(args.expect_counts),
        )
    except AuditError as exc:
        print(f"audit could not run: {exc}", file=sys.stderr)
        return 2
    except NpzError as exc:
        # A single malformed file must never produce a traceback: the audit reports, it does not
        # crash, and the message never echoes row content.
        print(f"audit could not run: unreadable NPZ — {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"audit could not run: filesystem error — {exc}", file=sys.stderr)
        return 3

    print(render(report))
    if args.limit:
        print(f"\n  ! SAMPLED: {args.limit} files inspected — the counts are extrapolated, not proven")

    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
        print(f"\n  json            {target}")

    if args.resolution:
        target = Path(args.resolution)
        target.parent.mkdir(parents=True, exist_ok=True)
        historical = previous_escalation(target)
        target.write_text(render_resolution(report, historical=historical), encoding="utf-8")
        print(f"  resolution      {target}" + (" (prior escalation preserved)" if historical else ""))

    if report.ok:
        return 0
    print(f"\n  failed checks: {', '.join(report.failed())}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
