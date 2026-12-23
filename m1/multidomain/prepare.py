"""From a dataset's files to checked records with a split, before any embedding."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from m1.multidomain import splits as split_rules
from m1.multidomain.adapters import Adapter, Row
from m1.multidomain.duplicates import (
    FingerprintStore, StoredFingerprints, find_duplicates, pack, unpack,
)
from m1.multidomain.images import (
    SAME_PICTURE, ImageError, image_checksum, load_image, near_duplicates, outline,
)
from m1.multidomain.schema import (
    SPLITS, MultiDomainError, UnifiedRecord, load_records, problems_in, read_json,
    write_json, write_jsonl,
)

RECORDS, MANIFEST, REPORT = "records.jsonl", "split_manifest.json", "prepare_report.json"
DEFAULT_LIMIT, DEFAULT_SEED = 500, 20261223


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _group_key(row: Row) -> str:
    return next((f"{k}:{row[k]}" for k in ("article_id", "patient_id", "study_id")
                 if row.get(k)), f"source:{row['source_id']}")


def select_rows(rows: Sequence[Row], limit: int, seed: int, max_per_group: int | None
                ) -> list[Row]:
    """Up to ``limit`` rows, taking classes in turn so that a rare one is not lost.

    The order is a hash of the group's name, so the choice depends on nothing but the data
    and the seed. Published splits are filled in the usual proportions.
    """
    def key(text: str) -> str:
        return hashlib.sha256(f"{seed}\x1f{text}".encode()).hexdigest()

    if len({r["source_id"] for r in rows}) != len(rows):
        raise MultiDomainError("the dataset lists a source_id twice")
    by_split: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        by_split[row.get("split") or ""].append(row)
    if set(by_split) == {"", *by_split} and len(by_split) > 1:
        raise MultiDomainError("some rows have a published split and some do not")
    shares = {"train": 0.85, "test": 0.15} if set(by_split) == {"train", "test"} \
        else split_rules.RATIOS
    chosen: list[Row] = []
    for split, members in sorted(by_split.items()):
        quota = limit if split == "" else round(limit * shares[split])
        strata: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
        for row in members:
            strata[row.get("diagnosis") or ""][_group_key(row)].append(row)
        queues = [
            [sorted(groups[g], key=lambda r: key(r["source_id"]))[:max_per_group]
             for g in sorted(groups, key=key)]
            for _, groups in sorted(strata.items())
        ]
        taken = 0
        while taken < quota and any(queues):
            for queue in queues:
                if queue and taken < quota:
                    # A group may be cut at the quota; its other rows are simply not used.
                    part = queue.pop(0)[:quota - taken]
                    chosen += part
                    taken += len(part)
    return chosen


def prepare(
    adapter: Adapter, root: Path, out: Path, *, limit: int = DEFAULT_LIMIT,
    seed: int = DEFAULT_SEED, say: Callable[[str], None] = print,
    store: FingerprintStore | None = None, exhaustive: bool = False,
) -> dict[str, Any]:
    """Write records, split manifest and report. Bad images are listed, not hidden.

    ``store`` keeps image fingerprints for the next run and for other datasets.
    ``exhaustive`` looks for near-duplicates with the slow reference instead; the result is
    the same.
    """
    root, out = Path(root), Path(out)
    rows = list(adapter.rows(root))
    if not rows:
        raise MultiDomainError(f"{adapter.dataset}: no usable row under {root}")
    picked = select_rows(rows, limit, seed, adapter.max_per_group)
    say(f"{adapter.dataset}: {len(rows):,} usable rows, checking {len(picked):,} images")

    records, rejected = [], {}
    prints: dict[str, Any] = {}          # record -> fingerprint, or its key in the store
    for row in picked:
        name = f"{adapter.dataset}/{row['source_id']}"
        try:
            checksum = image_checksum(root, row["image_path"])
            pattern = store.of(root, row["image_path"], checksum) if store \
                else pack(outline(load_image(root, row["image_path"])))
            record = UnifiedRecord(**{
                "diagnosis": None, "patient_id": None, "study_id": None, "article_id": None,
                **row, "record_id": name, "dataset": adapter.dataset, "domain": adapter.domain,
                "split": row.get("split") or "train", "labels": tuple(row["labels"]),
                "image_checksum": checksum,
            })
        except ImageError as exc:
            rejected[name] = str(exc)
            continue
        if problems := problems_in(record):
            rejected[name] = "; ".join(problems)
            continue
        records.append(record)
        prints[name] = pattern
    if not records:
        raise MultiDomainError(f"{adapter.dataset}: every selected image was rejected")

    linked, search = _linked(prints, store, exhaustive, say)
    groups = split_rules.group_records(records, linked)
    set_aside: dict[str, str] = {}
    if adapter.splits == "grouped":
        records = split_rules.with_split(
            records, split_rules.assign_splits(records, groups, seed=seed))
        method = "whole groups by patient, study, article and near-identical image"
    else:
        method = "published splits; training records tied to held-out ones set aside"
        set_aside = split_rules.quarantine(records, groups)
        records = [r for r in records if r.record_id not in set_aside]
        if adapter.splits == "published-train-divided":
            method += "; val cut out of the published training split"
            train = [r for r in records if r.split == "train"]
            cut = split_rules.assign_splits(
                train, groups, seed=seed, ratios={"train": 0.82, "val": 0.18, "test": 0.0})
            records = [replace(r, split=cut.get(r.record_id, r.split)) for r in records]
    records.sort(key=lambda r: r.record_id)

    manifest = split_rules.split_manifest(
        adapter.dataset, records, groups, method=method,
        seed=None if adapter.splits == "published" else seed,
        set_aside=set_aside, linked=linked)
    split_rules.require_no_leakage(records, manifest)
    write_jsonl(out / RECORDS, (r.to_dict() for r in records))
    write_json(out / MANIFEST, manifest)
    report = {
        "schema": "mmed.prepare/1", "dataset": adapter.dataset, "domain": adapter.domain,
        "substitute": adapter.substitute, "root": str(root.resolve()), "created": utc_now(),
        "usable_rows": len(rows), "limit": limit, "selected": len(picked),
        "records": len(records), "splits": {s: sum(r.split == s for r in records) for s in SPLITS},
        "rejected": rejected, "set_aside": len(set_aside),
        "text_types": dict(Counter(r.text_type for r in records)),
        "diagnoses": dict(Counter(r.diagnosis for r in records if r.diagnosis)),
        "licenses": dict(Counter(r.license for r in records)),
        "near_duplicate_pairs": len(linked), "near_duplicate_from": SAME_PICTURE,
        "near_duplicate_search": search,
        "largest_group": max(Counter(groups.values()).values()),
        "held_out_texts_repeated_in_train": split_rules.repeated_texts(records),
        "records_sha256": file_sha256(out / RECORDS), "split_manifest_sha256": manifest["sha256"],
    }
    write_json(out / REPORT, report)
    return report


def _linked(prints: Mapping[str, Any], store: FingerprintStore | None, exhaustive: bool,
            say: Callable[[str], None]) -> tuple[list[tuple[str, str, float]], dict[str, Any]]:
    """Near-duplicate pairs among the pictures, and how they were looked for."""
    import numpy

    names = sorted(prints)
    values = [prints[n] for n in names]
    rows = StoredFingerprints(store, values) if store else numpy.stack(values)
    if not exhaustive:
        return find_duplicates(names, rows, say=say)
    pairs = near_duplicates({n: unpack(rows[i:i + 1])[0] for i, n in enumerate(names)})
    return pairs, {"method": "every pair", "images": len(names),
                   "pairs": len(names) * (len(names) - 1) // 2, "found": len(pairs)}


def load_prepared(out: Path) -> tuple[list[UnifiedRecord], dict[str, Any], dict[str, Any]]:
    """Records, split manifest and report, re-checked against each other."""
    out = Path(out)
    report, manifest = read_json(out / REPORT), read_json(out / MANIFEST)
    if file_sha256(out / RECORDS) != report["records_sha256"]:
        raise MultiDomainError(f"{out / RECORDS} changed after it was prepared")
    records = load_records(out / RECORDS)
    split_rules.require_no_leakage(records, manifest)
    return records, manifest, report


def recheck(out: Path, root: Path) -> list[str]:
    """Problems with the image files behind prepared records: missing, changed, unreadable."""
    problems = []
    for record in load_prepared(out)[0]:
        try:
            if image_checksum(root, record.image_path) != record.image_checksum:
                problems.append(f"{record.record_id}: the image file changed")
            else:
                load_image(root, record.image_path)
        except ImageError as exc:
            problems.append(f"{record.record_id}: {exc}")
    return problems


def describe(report: Mapping[str, Any]) -> str:
    counts = report["splits"]
    return (f"{report['dataset']}: {report['records']} records "
            f"({counts['train']} train, {counts['val']} val, {counts['test']} test), "
            f"{len(report['rejected'])} rejected, {report['set_aside']} set aside, "
            f"{report['near_duplicate_pairs']} near-duplicate pairs, "
            f"largest group {report['largest_group']}")
