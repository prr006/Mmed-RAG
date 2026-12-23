"""Splits by patient, study and article, made before anything is embedded.

Records that share a patient, a study, an article, an identical image or a near-identical
image form one group, and a group is never divided. A dataset that publishes its own splits
keeps them; there, a training record tied to a held-out one is set aside, not moved.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any, Iterable, Mapping, Sequence

from m1.multidomain.schema import SPLITS, MultiDomainError, UnifiedRecord

SCHEMA = "mmed.splits/1"
RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
_HELD_OUT_FIRST = ("test", "val", "train")


class LeakageError(MultiDomainError):
    """Something tied to a held-out record would reach the searchable corpus."""


def _digest(*parts: object) -> str:
    return hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()


def identity_keys(record: UnifiedRecord) -> list[tuple[str, str]]:
    """What ties a record to others: the same value means the same group."""
    keys = [("image", record.image_checksum)]
    for name in ("patient_id", "study_id", "article_id"):
        if value := getattr(record, name):
            keys.append((name, f"{record.dataset}/{value}"))
    return keys


def group_records(
    records: Sequence[UnifiedRecord], linked: Iterable[tuple[str, str, float]] = ()
) -> dict[str, str]:
    """``record_id -> group id`` over shared identities and near-duplicate pairs."""
    parent = {r.record_id: r.record_id for r in records}
    if len(parent) != len(records):
        raise MultiDomainError("record_id used twice")

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def join(a: str, b: str) -> None:
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    owner: dict[tuple[str, str], str] = {}
    for record in records:
        for key in identity_keys(record):
            join(owner.setdefault(key, record.record_id), record.record_id)
    for one, other, _ in linked:
        join(one, other)
    return {name: find(name) for name in parent}


def assign_splits(
    records: Sequence[UnifiedRecord], groups: Mapping[str, str], *, seed: int,
    ratios: Mapping[str, float] = RATIOS,
) -> dict[str, str]:
    """Give whole groups to splits, class by class, in an order fixed by ``seed``."""
    if set(ratios) != set(SPLITS) or abs(sum(ratios.values()) - 1) > 1e-9:
        raise ValueError("ratios must cover train, val and test and add up to 1")
    members: dict[str, list[UnifiedRecord]] = defaultdict(list)
    for record in records:
        members[groups[record.record_id]].append(record)
    strata: dict[str, list[str]] = defaultdict(list)
    for name, group in members.items():
        classes = Counter(r.diagnosis or "" for r in group)
        strata[min(classes, key=lambda c: (-classes[c], c))].append(name)

    out: dict[str, str] = {}
    for stratum, names in sorted(strata.items()):
        names.sort(key=lambda n: _digest(seed, stratum, n))
        total = sum(len(members[n]) for n in names)
        filled: Counter[str] = Counter()
        for name in names:
            # The split furthest below its share takes the next group.
            split = max(SPLITS, key=lambda s: (ratios[s] * total - filled[s], ratios[s]))
            filled[split] += len(members[name])
            out.update({r.record_id: split for r in members[name]})
    return out


def quarantine(
    records: Sequence[UnifiedRecord], groups: Mapping[str, str]
) -> dict[str, str]:
    """Records that published splits place on both sides, with the reason to set them aside.

    The held-out side wins: test before val before train.
    """
    present: dict[str, set[str]] = defaultdict(set)
    for record in records:
        present[groups[record.record_id]].add(record.split)
    out = {}
    for record in records:
        kept = next(s for s in _HELD_OUT_FIRST if s in present[groups[record.record_id]])
        if record.split != kept:
            out[record.record_id] = (
                f"shares a patient, study, article or image with a {kept} record")
    return out


def split_manifest(
    dataset: str, records: Sequence[UnifiedRecord], groups: Mapping[str, str], *,
    method: str, seed: int | None, set_aside: Mapping[str, str] | None = None,
    linked: Sequence[tuple[str, str, float]] = (),
) -> dict[str, Any]:
    """The split of every record, with a digest that indexes and runs refer to."""
    assignments = {r.record_id: {"split": r.split, "group": groups[r.record_id]}
                   for r in sorted(records, key=lambda r: r.record_id)}
    body = {
        "schema": SCHEMA, "dataset": dataset, "method": method, "seed": seed,
        "counts": {s: sum(r.split == s for r in records) for s in SPLITS},
        "groups": len({v["group"] for v in assignments.values()}),
        "near_duplicate_pairs": [list(pair) for pair in linked],
        "set_aside": dict(sorted((set_aside or {}).items())),
        "assignments": assignments,
    }
    return {**body, "sha256": manifest_digest(body)}


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    body = {k: v for k, v in manifest.items() if k != "sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def leakage(
    records: Sequence[UnifiedRecord], manifest: Mapping[str, Any] | None = None
) -> list[str]:
    """Every tie between splits, as sentences. An empty list means none was found."""
    out = []
    owner: dict[tuple[str, str], tuple[str, str]] = {}
    for record in records:
        for key in identity_keys(record):
            split, name = owner.setdefault(key, (record.split, record.record_id))
            if split != record.split:
                out.append(f"{key[0]} shared by {name} ({split}) and "
                           f"{record.record_id} ({record.split})")
    if manifest is not None:
        if manifest.get("sha256") != manifest_digest(manifest):
            out.append("the split manifest does not match its own digest")
        assigned = manifest["assignments"]
        by_group: dict[str, str] = {}
        for record in records:
            entry = assigned.get(record.record_id)
            if entry is None:
                out.append(f"{record.record_id} is not in the split manifest")
            elif entry["split"] != record.split:
                out.append(f"{record.record_id} is {record.split} but the manifest says "
                           f"{entry['split']}")
            elif by_group.setdefault(entry["group"], record.split) != record.split:
                out.append(f"group {entry['group']} is divided between splits")
        if missing := set(assigned) - {r.record_id for r in records}:
            out.append(f"{len(missing)} manifest record(s) are not in the records file")
    return out


def require_no_leakage(
    records: Sequence[UnifiedRecord], manifest: Mapping[str, Any] | None = None
) -> None:
    if found := leakage(records, manifest):
        raise LeakageError(f"{len(found)} leak(s): " + "; ".join(found[:5]))


def repeated_texts(records: Sequence[UnifiedRecord]) -> dict[str, int]:
    """Held-out records whose own words also occur in training, per split.

    Reported, not removed: formulaic reports repeat between different patients. Labels are
    left out, because every image of a class carries the same one.
    """
    def norm(record: UnifiedRecord) -> str:
        return " ".join(record.original_text.lower().split())

    written = [r for r in records if r.text_type != "diagnostic_label"]
    train = {norm(r) for r in written if r.split == "train"}
    return {split: sum(r.split == split and norm(r) in train for r in written)
            for split in ("val", "test")}


def with_split(records: Sequence[UnifiedRecord], assigned: Mapping[str, str]
               ) -> list[UnifiedRecord]:
    return [replace(r, split=assigned[r.record_id]) for r in records]
