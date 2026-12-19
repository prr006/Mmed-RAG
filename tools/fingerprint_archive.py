#!/usr/bin/env python3
"""Fingerprint a FairVLMed archive without extracting it (S1 conditions 4-9).

Read-only by construction: the archive is opened for reading, entries are CRC-checked in
memory by ``zipfile.testzip()``, and CSV members are decoded in memory only. **No entry is
ever written to disk.** The single file this tool creates is its own JSON report.

    python3 tools/fingerprint_archive.py --zip ~/data/FairVLMed/dataset.zip

Exit codes
    0   archive fingerprinted, split resolved, mapping unambiguous
    2   integrity failure, unresolved split (D28) or ambiguous mapping  -> halt S1
    3   archive not found
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from m1.data.source import (  # noqa: E402
    SPLIT_DIRECTORIES,
    JoinUnresolved,
    SplitUnresolved,
    detect_join_column,
    render_escalation,
    resolve_join_column,
    resolve_split,
)
from tools.preflight_dataset import analyze_zip, disk_report  # noqa: E402

CHUNK = 1 << 20
SOURCE_URL = "https://huggingface.co/datasets/harvardairobotics/FairVLMed"
LICENCE = "CC BY-NC-ND 4.0 — non-commercial research only; never for clinical decision or patient care"
CSVS_OF_INTEREST = (
    "data_summary.csv",
    "split_files.csv",
    "gpt-4_summarized_notes.csv",
    "original_notes.csv",
    "meta_all.csv",
)


def sha256_stream(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_crc(archive: zipfile.ZipFile) -> dict:
    """CRC-32 for every member, via testzip(). Decompresses in memory; writes nothing."""
    try:
        bad = archive.testzip()
    except zipfile.BadZipFile as exc:      # a member is damaged beyond the CRC field itself
        return {"checked": len(archive.infolist()), "ok": False, "first_bad_entry": str(exc)}
    return {"checked": len(archive.infolist()), "ok": bad is None, "first_bad_entry": bad}


def read_csv_member(archive: zipfile.ZipFile, member: str, *, max_bytes: int = 64 << 20) -> dict | None:
    """Decode one CSV member in memory. Never extracted to disk.

    Parsed with :mod:`csv`, not by splitting on commas: the annotation carries free-text clinical
    notes with commas, quotes and embedded newlines.
    """
    try:
        info = archive.getinfo(member)
    except KeyError:
        return None
    if info.file_size > max_bytes:
        return {"name": member, "skipped": f"{info.file_size} bytes exceeds in-memory cap"}
    try:
        raw = archive.read(member).decode("utf-8-sig", errors="replace")
    except zipfile.BadZipFile:            # damaged member: report, never crash
        return {"name": member, "header": [], "error": "bad-crc"}
    reader = csv.reader(io.StringIO(raw, newline=""))
    try:
        header = [cell.strip() for cell in next(reader)]
    except StopIteration:
        return {"name": member, "header": [], "rows": 0}
    rows = sum(1 for row in reader if row and any(cell.strip() for cell in row))
    return {"name": member, "header": header, "rows": rows}


def filename_values(archive: zipfile.ZipFile, member: str, column: str) -> list[str] | None:
    """Values of the join column, in memory, parsed as CSV (quoted fields respected)."""
    try:
        raw = archive.read(member).decode("utf-8-sig", errors="replace")
    except (KeyError, zipfile.BadZipFile):
        return None
    reader = csv.reader(io.StringIO(raw, newline=""))
    try:
        header = [cell.strip() for cell in next(reader)]
    except StopIteration:
        return []
    folded = {name.lower(): index for index, name in enumerate(header)}
    if column.lower() not in folded:
        return None
    index = folded[column.lower()]
    return [row[index].strip() for row in reader if index < len(row)]


def read_csv_column(path: str | Path, column: str, *, max_bytes: int = 64 << 20) -> tuple[str, list[str]]:
    """Header + one column from a CSV on disk (the official annotation may live outside the tree)."""
    target = Path(path).expanduser()
    if not target.is_file():
        return "", []
    if target.stat().st_size > max_bytes:
        return "", []
    with target.open("r", encoding="utf-8-sig", newline="", errors="replace") as handle:
        reader = csv.reader(handle)
        try:
            header = [cell.strip() for cell in next(reader)]
        except StopIteration:
            return "", []
        folded = {name.lower(): index for index, name in enumerate(header)}
        if column.lower() not in folded:
            return header, []
        index = folded[column.lower()]
        values = [row[index].strip() for row in reader if index < len(row)]
    return header, values


def npz_by_split(archive: zipfile.ZipFile) -> dict[str, set[str]]:
    """Basenames of every .npz, grouped by the split directory it sits under."""
    grouped: dict[str, set[str]] = {}
    for info in archive.infolist():
        if info.is_dir() or not info.filename.lower().endswith(".npz"):
            continue
        parts = info.filename.split("/")
        for component in reversed(parts[:-1]):
            canonical = SPLIT_DIRECTORIES.get(component.strip().lower())
            if canonical is not None:
                grouped.setdefault(canonical, set()).add(parts[-1])
                break
    return grouped


def verify_mapping(csv_values: list[str], npz_names: set[str]) -> dict:
    """Compare published filenames against archive members. Never repairs, only reports.

    Two distinct questions, deliberately kept apart:

    * **mapping** — does the *whole* corpus join? Published set vs member set, equality only.
    * **coverage** — is *every* member annotated? Per split, subset relation only. The notes
      CSV carries no split column, so per-split equality would be a category error: the CSV
      cannot know which directory a file lives in.

    A perfect stem-only correspondence is reported as ambiguous for a human ruling
    (condition 10). It is never silently normalised — that would be guessing the mapping.
    """
    published = set(csv_values)
    exact = published & npz_names
    npz_stems = {name[:-4] if name.lower().endswith(".npz") else name for name in npz_names}
    csv_stems = {value[:-4] if value.lower().endswith(".npz") else value for value in published}
    stem_exact = published & npz_stems
    report = {
        "csv_values": len(published),
        "npz_members": len(npz_names),
        "exact_matches": len(exact),
        "npz_without_row": len(npz_names - published),
        "row_without_npz": len(published - npz_names),
        "stem_only_matches": len(stem_exact),
        "missing_examples": sorted(npz_names - published)[:5],
        "orphan_examples": sorted(published - npz_names)[:5],
    }
    if published == npz_names:
        report["status"] = "match"
    elif len(stem_exact) == len(published) and csv_stems == npz_stems and len(published) == len(npz_names):
        report["status"] = "ambiguous-stem-relative"
        report["reason"] = (
            "CSV values and NPZ basenames agree perfectly once the .npz suffix is ignored. "
            "Upstream compares them verbatim, so this is NOT the published mapping. "
            "Requires a human ruling (condition 10) — not normalised automatically."
        )
    else:
        report["status"] = "mismatch"
        report["reason"] = "published filenames do not correspond to archive members"
    return report


def verify_coverage(csv_values: list[str], npz_names: set[str]) -> dict:
    """Every member of this split must appear in the annotation CSV."""
    published = set(csv_values)
    missing = npz_names - published
    return {
        "npz_members": len(npz_names),
        "annotated": len(npz_names) - len(missing),
        "missing": len(missing),
        "missing_examples": sorted(missing)[:5],
        "status": "complete" if not missing else "incomplete",
    }


def fingerprint(zip_path: str | Path, *, deep_crc: bool = True,
                annotations: str | Path | None = None) -> dict:
    archive_path = Path(zip_path).expanduser()
    if not archive_path.is_file():
        return {"status": "archive-missing", "path": str(archive_path), "source": SOURCE_URL}

    report: dict = {
        "source": SOURCE_URL,
        "licence": LICENCE,
        "path": str(archive_path.resolve()),
        "size_bytes": archive_path.stat().st_size,
        "disk": disk_report(archive_path.parent),
        "messages": [],
        "status": "unknown",
    }
    report["sha256"] = sha256_stream(archive_path)

    external: dict = {"path": None, "header": [], "values": []}
    if annotations is not None:
        external["path"] = str(Path(annotations).expanduser())
        header, values = read_csv_column(annotations, "filename")
        external["header"], external["values"] = header, values
        report["annotations"] = {"path": external["path"], "header": header[:12], "values": len(values)}
        if not header:
            report["messages"].append(f"annotation CSV unusable or unreadable: {external['path']}")

    with zipfile.ZipFile(archive_path) as archive:
        report["crc"] = verify_crc(archive) if deep_crc else {"skipped": True}
        report["zip"] = analyze_zip(archive_path)

        members = {i.filename for i in archive.infolist() if not i.is_dir()}
        report["csvs"] = {}
        for name in CSVS_OF_INTEREST:
            match = next((m for m in members if m.rsplit("/", 1)[-1] == name), None)
            if match:
                report["csvs"][name] = {**read_csv_member(archive, match), "member": match}

        directory_names = report["zip"]["directory_names"]
        counts = dict(report["zip"]["npz_counts"])
        header = (report["csvs"].get("data_summary.csv") or {}).get("header", []) or external["header"]
        split_rows = (report["csvs"].get("split_files.csv") or {}).get("rows")

        try:
            evidence = resolve_split(
                directory_names=directory_names,
                csv_header=header,
                split_file_rows=split_rows,
                counts=counts,
            )
            report["split"] = {"source": evidence.source, "detail": evidence.detail, "summary": evidence.summary()}
            report["status"] = "split-resolved"
        except SplitUnresolved as exc:
            report["status"] = "halted-split-unresolved"
            report["messages"].append(str(exc))

        # ---- condition 9: annotation-to-NPZ mapping, per split and overall ----
        notes_name = next(
            (n for n in ("gpt-4_summarized_notes.csv", "original_notes.csv") if n in report["csvs"]), None
        )
        report["mapping"] = {"notes_csv": notes_name, "column": None, "status": "not-checked"}
        if notes_name is None and external["values"]:
            notes_name = "external data_summary.csv"
            report["csvs"].setdefault(notes_name, {"header": external["header"], "values": len(external["values"]),
                                                   "member": None, "external": external["path"]})
            report["mapping"]["notes_csv"] = notes_name
        if notes_name:
            notes_header = report["csvs"][notes_name]["header"]
            column = detect_join_column(notes_header)
            report["mapping"]["column"] = column
            try:
                column = resolve_join_column(notes_header)
            except JoinUnresolved as exc:
                report["mapping"]["status"] = "halted-join-unresolved"
                report["messages"].append(str(exc))
                report["status"] = "halted-join-unresolved"
            else:
                values = (
                    external["values"]
                    if report["csvs"][notes_name].get("member") is None
                    else filename_values(archive, report["csvs"][notes_name]["member"], column)
                )
                grouped = npz_by_split(archive)
                every_npz = set().union(*grouped.values()) if grouped else set()
                report["mapping"]["overall"] = verify_mapping(values or [], every_npz)
                report["mapping"]["per_split"] = {
                    split: verify_coverage(values or [], names) for split, names in sorted(grouped.items())
                }
                overall = report["mapping"]["overall"]["status"]
                coverage = {c["status"] for c in report["mapping"]["per_split"].values()}
                if overall == "ambiguous-stem-relative":
                    report["mapping"]["status"] = "ambiguous-stem-relative"
                elif overall == "mismatch":
                    report["mapping"]["status"] = "mismatch"
                elif coverage == {"complete"}:
                    report["mapping"]["status"] = "verified"
                else:
                    report["mapping"]["status"] = "incomplete-coverage"

        if report["status"] == "split-resolved" and report["mapping"].get("status") not in ("verified", None):
            report["status"] = "halted-mapping-ambiguous" if report["mapping"]["status"] != "mismatch" else "halted-mapping-mismatch"

    if not report.get("crc", {}).get("ok", True):
        report["status"] = "halted-integrity"
        report["messages"].append(f"CRC-32 failure at {report['crc']['first_bad_entry']}")
    return report


def render(report: dict) -> str:
    if report["status"] == "archive-missing":
        return (
            "MMed-RAG M1 · S1 archive fingerprint\n"
            f"  MISSING: no archive at {report['path']}\n"
            "  Nothing was extracted. Download first:\n"
            f"    {report['source']}"
        )
    out = [
        "MMed-RAG M1 · S1 archive fingerprint (read-only: no member was extracted)",
        f"  source          {report['source']}",
        f"  licence         {report['licence']}",
        f"  path            {report['path']}",
        "",
        f"  size            {report['size_bytes']} bytes ({report['size_bytes'] / 1e9:.3f} GB)",
        f"  sha256          {report['sha256']}",
        f"  crc32 entries   {report['crc'].get('checked')} checked, "
        f"{'all OK' if report['crc'].get('ok') else 'FAILED at ' + str(report['crc'].get('first_bad_entry'))}",
        "",
    ]
    z = report["zip"]
    out += [
        f"  entries         {z['entries']} ({z['files']} files, {z['npz_files']} NPZ)",
        f"  uncompressed    {z['uncompressed_bytes']} bytes ({z['uncompressed_bytes'] / 1e9:.3f} GB)",
        f"  compression     {z['compressed_bytes'] / max(z['uncompressed_bytes'], 1):.1%} of uncompressed",
        f"  split dirs      {z['split_directories'] or 'none'}",
        f"  npz per split   {z['npz_counts'] or 'none'}",
        f"  headroom        {report['disk']['free_gb']:.1f} GB free on the archive's filesystem",
        "",
    ]
    if report.get("annotations"):
        a = report["annotations"]
        out.append(f"  annotations     {a['path']} ({a['values']} filename values, header {a['header'][:8]})")
        out.append("")
    for name, info in (report.get("csvs") or {}).items():
        out.append(f"  {name}: {info.get('header', [])[:9]}  ({info.get('rows')} rows)")
    if not report.get("csvs"):
        out.append("  csvs            none found")
    out.append("")
    split = report.get("split")
    out.append(f"  SPLIT           {split['summary'] if split else 'UNRESOLVED'}")
    mapping = report.get("mapping") or {}
    if mapping.get("status") != "not-checked":
        out.append(f"  MAPPING         {mapping.get('status')} via {mapping.get('notes_csv')}::"
                   f"{mapping.get('column')!r}")
        overall = mapping.get("overall") or {}
        if overall:
            out += [
                f"    exact matches {overall['exact_matches']} of {overall['csv_values']} published "
                f"vs {overall['npz_members']} members",
                f"    npz no row    {overall['npz_without_row']}   rows no npz {overall['row_without_npz']}",
            ]
        if mapping.get("per_split"):
            out.append("    coverage      " + ", ".join(
                f"{split}:{info['annotated']}/{info['npz_members']} {info['status']}"
                for split, info in mapping["per_split"].items()))
        if overall.get("reason"):
            out.append(f"    ! {overall['reason']}")
    else:
        out.append("  MAPPING         not checked (no notes CSV in the archive)")
    out += ["", f"  STATUS          {report['status']}"]
    for message in report["messages"]:
        out.append(f"    ! {message}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", required=True, help="path to dataset.zip (read, never extracted)")
    parser.add_argument("--out", default=None, help="write the fingerprint JSON here")
    parser.add_argument("--escalate", nargs="?", const="audit/split_escalation.md", default=None,
                        help="write the D28 escalation if the split or mapping is unresolved")
    parser.add_argument("--annotations", default=None,
                        help="official data_summary.csv on disk, for the split/mapping check")
    parser.add_argument("--skip-crc", action="store_true", help="skip the CRC-32 pass (faster, weaker)")
    args = parser.parse_args(argv)

    report = fingerprint(args.zip, deep_crc=not args.skip_crc, annotations=args.annotations)
    print(render(report))

    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n  json            {target}")

    if report["status"].startswith("halted") and args.escalate and report.get("zip"):
        z = report["zip"]
        body = render_escalation(
            dataset_root=report["path"],
            directory_names=z["directory_names"],
            csv_header=(report.get("csvs", {}).get("data_summary.csv") or {}).get("header", []),
            split_file_present="split_files.csv" in report.get("csvs", {}),
            notes=report["messages"] or [report["status"]],
        )
        target = Path(args.escalate)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
        print(f"  escalation      {target}")

    if report["status"] == "archive-missing":
        return 3
    return 0 if report["status"] == "split-resolved" else 2


if __name__ == "__main__":
    raise SystemExit(main())
