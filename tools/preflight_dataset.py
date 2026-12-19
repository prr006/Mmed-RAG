"""S1 preflight — read-only reconnaissance of the FairVLMed release.

This tool **downloads nothing, extracts nothing, and installs nothing.** It answers
the questions that must be settled before any byte is moved:

  1. is the dataset already on disk, and where?
  2. how much space is free, and what would the archive need?
  3. what is *inside* the archive — file count, uncompressed size, split directories
     — read from the ZIP central directory, without extracting?
  4. which authoritative artefact defines the official split (D28)?
  5. which column joins an NPZ file to its annotation row?

If (4) or (5) cannot be answered from a published artefact, the tool writes the D28
escalation and exits 2. It never substitutes id ranges or filename arithmetic.

Source of record: https://huggingface.co/datasets/harvardairobotics/FairVLMed
Data licence: CC BY-NC-ND 4.0 — non-commercial research only, never clinical use.

Usage:
    python3 tools/preflight_dataset.py                      # search the workspace only
    python3 tools/preflight_dataset.py --root ~/FairVLMed
    python3 tools/preflight_dataset.py --zip ~/FairVLMed/dataset.zip --escalate
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m1 import config  # noqa: E402
from m1.data.source import (  # noqa: E402
    JOIN_COLUMN_CANDIDATES,
    SPLIT_DIRECTORIES,
    SPLIT_COLUMN_CANDIDATES,
    SplitUnresolved,
    JoinUnresolved,
    detect_join_column,
    match_split_directories,
    render_escalation,
    resolve_join_column,
    resolve_split,
)

SOURCE_URL = "https://huggingface.co/datasets/harvardairobotics/FairVLMed"
LICENCE = "CC BY-NC-ND 4.0 — non-commercial research only; never for clinical decisions or patient care"
STATED_TOTAL_BYTES = 2_670_000_000  # [V-prior] Dataset/dataset.zip ≈ 2.67 GB, unverified here

PRESENCE_PATTERNS = ("dataset.zip", "data_summary.csv", "split_files.csv", "meta_all.csv")


# --------------------------------------------------------------------------- #
# Read-only probes
# --------------------------------------------------------------------------- #
def disk_report(path: str | Path = "/") -> dict:
    usage = shutil.disk_usage(str(path))
    return {
        "path": str(path),
        "total_gb": usage.total / 1e9,
        "used_gb": usage.used / 1e9,
        "free_gb": usage.free / 1e9,
    }


def find_candidates(roots: list[str | Path]) -> dict[str, list[str]]:
    """Look for the archive and the annotation files. Read-only."""
    found: dict[str, list[str]] = {name: [] for name in PRESENCE_PATTERNS}
    for root in roots:
        base = Path(root).expanduser()
        if not base.exists():
            continue
        for pattern in PRESENCE_PATTERNS:
            for hit in base.rglob(pattern):
                found[pattern].append(str(hit))
    return found


def read_csv_header(path: str | Path, *, max_bytes: int = 65536) -> list[str]:
    """First CSV row only — enough to see whether a split column exists."""
    raw = Path(path).read_bytes()[:max_bytes].decode("utf-8-sig", errors="replace")
    first_line = raw.splitlines()[0] if raw.splitlines() else ""
    try:
        return [field.strip() for field in next(csv.reader(io.StringIO(first_line)))]
    except StopIteration:  # pragma: no cover - empty file
        return []


def analyze_zip(path: str | Path, *, largest: int = 5) -> dict:
    """Read the ZIP central directory. Nothing is extracted, nothing is inflated.

    Split directories are located at **any depth**: the release nests them under a
    wrapper (``Harvard-FairVLMed/Training/...``), so matching only the top level would
    report "no split" on a perfectly good archive. Finding them here also yields the
    per-split file counts *before* a single byte is extracted.
    """
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        files = [info for info in infos if not info.is_dir()]
        directory_names: set[str] = set()
        prefixes: dict[str, str] = {}
        counts: dict[str, int] = {}
        for info in files:
            parts = info.filename.split("/")
            directories = parts[:-1]
            directory_names.update(directories)
            is_npz = info.filename.lower().endswith(".npz")
            for depth, component in enumerate(directories):
                canonical = SPLIT_DIRECTORIES.get(component.strip().lower())
                if canonical is None:
                    continue
                prefixes.setdefault(canonical, "/".join(parts[: depth + 1]))
                if is_npz:
                    counts[canonical] = counts.get(canonical, 0) + 1
        npz = [info for info in files if info.filename.lower().endswith(".npz")]
        biggest = sorted(files, key=lambda i: i.file_size, reverse=True)[:largest]
        return {
            "entries": len(infos),
            "files": len(files),
            "uncompressed_bytes": sum(info.file_size for info in files),
            "compressed_bytes": sum(info.compress_size for info in files),
            "top_level": sorted({info.filename.split("/", 1)[0] for info in infos if "/" in info.filename}),
            "directory_names": sorted(directory_names),
            "split_directories": prefixes,
            "npz_counts": counts,
            "npz_files": len(npz),
            "npz_uncompressed_bytes": sum(info.file_size for info in npz),
            "largest": [(i.filename, i.file_size) for i in biggest],
        }


def analyze_tree(root: str | Path, *, max_npz: int = 20000) -> dict:
    """Inspect an already-extracted tree. Read-only."""
    base = Path(root).expanduser()
    if not base.is_dir():
        return {"exists": False}
    entries = sorted(p.name for p in base.iterdir())
    split_dirs = match_split_directories(entries)
    counts: dict[str, int] = {}
    for directory in split_dirs.values():
        folder = base / directory
        if folder.is_dir():
            files = [p for p in folder.glob("*.npz") if p.is_file()][:max_npz]
            counts[directory] = len(files)
    csvs = {}
    for name in (*PRESENCE_PATTERNS[1:], "original_notes.csv", "gpt-4_summarized_notes.csv"):
        candidate = base / name
        if candidate.is_file():
            csvs[name] = {"path": str(candidate), "header": read_csv_header(candidate)}
    return {
        "exists": True,
        "root": str(base),
        "entries": entries,
        "split_directories": split_dirs,
        "npz_counts": counts,
        "csvs": csvs,
    }


# --------------------------------------------------------------------------- #
# Decision
# --------------------------------------------------------------------------- #
def read_csv_rows(path: str | Path, *, max_bytes: int = 64 << 20) -> int:
    """Count data records.

    Counting *lines* would overcount: these CSVs carry free-text notes with quoted newlines, and
    one record can span several physical lines. Only ``csv.reader`` knows where a record ends.
    """
    rows = 0
    with Path(path).open("r", encoding="utf-8-sig", newline="", errors="replace") as handle:
        reader = csv.reader(handle)
        next(reader, None)                       # header
        for row in reader:
            if row and any(cell.strip() for cell in row):
                rows += 1
    return rows


def preflight(
    *,
    roots: list[str | Path] | None = None,
    zip_path: str | Path | None = None,
    dataset_root: str | Path | None = None,
    escalate_path: str | Path | None = None,
    annotations: str | Path | None = None,
) -> dict:
    """Assemble the evidence and decide. Returns a report dict; never downloads."""
    roots = roots or [ROOT]
    report: dict = {
        "source": SOURCE_URL,
        "licence": LICENCE,
        "disk": disk_report(Path(roots[0]).expanduser() if Path(roots[0]).expanduser().exists() else "/"),
        "candidates": find_candidates(roots),
        "zip": None,
        "tree": None,
        "split": None,
        "join_column": None,
        "annotations": None,
        "status": "unknown",
        "messages": [],
    }

    # The official annotation CSV may live outside the extracted tree — that is the
    # layout on the acquisition machine. It is read, never copied into the tree.
    if annotations is not None:
        source = Path(annotations).expanduser()
        if source.is_file():
            report["annotations"] = {
                "path": str(source),
                "header": read_csv_header(source),
                "rows": read_csv_rows(source),
            }
        else:
            report["messages"].append(f"annotation CSV not found: {source}")

    if zip_path is not None:
        archive = Path(zip_path).expanduser()
        if archive.is_file():
            report["zip"] = {"path": str(archive), "size_bytes": archive.stat().st_size, **analyze_zip(archive)}
        else:
            report["messages"].append(f"zip not found: {archive}")

    if dataset_root is not None:
        report["tree"] = analyze_tree(dataset_root)

    directory_names: list[str] = []
    header: list[str] = []
    split_file_rows = None
    counts: dict[str, int] = {}
    if report["zip"]:
        directory_names = report["zip"]["directory_names"]
        counts = dict(report["zip"]["npz_counts"])
    if report["annotations"] and not header:
        header = report["annotations"]["header"]
    if report["tree"] and report["tree"].get("exists"):
        directory_names = directory_names or report["tree"]["entries"]
        counts = {
            config.TRAIN if d == "Training" else config.VAL if d == "Validation" else config.TEST: n
            for d, n in (report["tree"].get("npz_counts") or {}).items()
        }
        for name, info in (report["tree"].get("csvs") or {}).items():
            if name == "data_summary.csv":
                header = info["header"]
            if name == "split_files.csv":
                split_file_rows = 1

    inspected = bool(report["zip"]) or bool(report["tree"] and report["tree"].get("exists"))
    if not inspected:
        report["status"] = "no-dataset"
        report["messages"].append(
            "nothing to inspect: no archive and no extracted tree at the searched paths. "
            "This is NOT a D28 halt — the dataset has simply not been fetched yet."
        )
        return report

    try:
        evidence = resolve_split(
            directory_names=directory_names,
            csv_header=header,
            split_file_rows=split_file_rows,
            counts=counts,
        )
        report["split"] = {"source": evidence.source, "detail": evidence.detail, "summary": evidence.summary()}
        report["status"] = "split-resolved"
    except SplitUnresolved as exc:
        report["status"] = "halted-split-unresolved"
        report["messages"].append(str(exc))
        if escalate_path is not None:
            body = render_escalation(
                dataset_root=str(dataset_root or zip_path or "(not supplied)"),
                directory_names=directory_names,
                csv_header=header,
                split_file_present=bool(split_file_rows),
                notes=report["messages"],
            )
            target = Path(escalate_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body, encoding="utf-8")
            report["escalation_written"] = str(target)

    if report["join_column"] is None and report["annotations"] and detect_join_column(header):
        column = detect_join_column(header)
        report["join_column"] = {"csv": report["annotations"]["path"], "column": column, "header": header}

    if report["tree"] and report["tree"].get("exists"):
        for name, info in (report["tree"].get("csvs") or {}).items():
            if name.endswith("notes.csv"):
                column = detect_join_column(info["header"])
                report["join_column"] = {"csv": name, "column": column, "header": info["header"]}
                if column is None:
                    try:
                        resolve_join_column(info["header"])
                    except JoinUnresolved as exc:
                        report["messages"].append(str(exc))
                        report["status"] = "halted-join-unresolved"
                break

    return report


def render(report: dict) -> str:
    disk = report["disk"]
    out = [
        "MMed-RAG M1 · S1 preflight (read-only: nothing downloaded, extracted or installed)",
        f"  source          {report['source']}",
        f"  licence         {report['licence']}",
        "",
        f"  disk            {disk['free_gb']:.1f} GB free of {disk['total_gb']:.1f} GB on {disk['path']}",
    ]

    present = {k: v for k, v in report["candidates"].items() if v}
    out.append(f"  already present {present if present else 'none of ' + ', '.join(PRESENCE_PATTERNS)}")

    if report["annotations"]:
        a = report["annotations"]
        out += ["", f"  annotations     {a['path']} ({a['rows']} rows)",
                f"    header        {a['header'][:9]}"]
    if report["zip"]:
        z = report["zip"]
        out += [
            "",
            f"  archive         {z['path']} ({z['size_bytes'] / 1e9:.2f} GB on disk)",
            f"    entries       {z['entries']} ({z['files']} files, {z['npz_files']} NPZ)",
            f"    uncompressed  {z['uncompressed_bytes'] / 1e9:.2f} GB",
            f"    compression   {z['compressed_bytes'] / max(z['uncompressed_bytes'], 1):.1%}",
            f"    top level     {z['top_level']}",
            f"    split dirs    {z['split_directories'] or 'none'}",
            f"    npz per split {z['npz_counts'] or 'none'} (from the index, before extraction)",
        ]
    if report["tree"] and report["tree"].get("exists"):
        t = report["tree"]
        out += [
            "",
            f"  extracted tree  {t['root']}",
            f"    entries       {t['entries']}",
            f"    split dirs    {t['split_directories'] or 'none'}",
            f"    npz counts    {t['npz_counts'] or 'none'}",
        ]
        for name, info in (t.get("csvs") or {}).items():
            out.append(f"    {name}: {info['header'][:8]}")

    if report["split"]:
        split_line = report["split"]["summary"]
    elif report["status"] == "no-dataset":
        split_line = "not inspected (dataset absent — nothing was extracted or downloaded)"
    else:
        split_line = "UNRESOLVED"
    out += ["", f"  SPLIT           {split_line}"]
    if report["join_column"]:
        column = report["join_column"]["column"]
        out.append(f"  JOIN KEY        {report['join_column']['csv']} -> {column!r}")
    elif report["tree"] and report["tree"].get("exists"):
        out.append("  JOIN KEY        UNRESOLVED (no notes CSV read)")
    out += ["", f"  STATUS          {report['status']}"]
    for message in report["messages"]:
        out.append(f"    ! {message}")
    if report.get("escalation_written"):
        out.append(f"  escalation      {report['escalation_written']}")
    out += [
        "",
        f"  expected directories    {[n.title() for n in sorted(SPLIT_DIRECTORIES)]}",
        f"  accepted split columns  {list(SPLIT_COLUMN_CANDIDATES)}",
        f"  accepted join columns   {list(JOIN_COLUMN_CANDIDATES)}",
        "  id-range inference      DISABLED BY CONSTRUCTION (no such code path exists)",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", action="append", default=None, help="directory to search (repeatable)")
    parser.add_argument("--zip", default=None, help="path to dataset.zip (read, never extracted)")
    parser.add_argument("--dataset-root", default=None, help="path to an already-extracted tree")
    parser.add_argument("--escalate", nargs="?", const="audit/split_escalation.md", default=None,
                        help="write the D28 escalation if the split cannot be resolved")
    parser.add_argument("--annotations", default=None,
                        help="official data_summary.csv, which may live outside the dataset tree")
    parser.add_argument("--json", default=None, help="write the report as JSON")
    args = parser.parse_args(argv)

    report = preflight(
        roots=args.root or [ROOT],
        zip_path=args.zip,
        dataset_root=args.dataset_root,
        escalate_path=args.escalate,
        annotations=args.annotations,
    )
    print(render(report))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n  json            {args.json}")
    return {"split-resolved": 0, "no-dataset": 3}.get(report["status"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
