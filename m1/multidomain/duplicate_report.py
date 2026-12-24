"""Every near-duplicate pair and every group behind ``largest_group``, for inspection.

The files say which pictures were tied, how strongly and through what. They do not say
whether a tie is right: that takes a look at the pictures. No file holds a time or a folder
of this computer, so the same images and library versions give the same bytes again.
"""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from m1.multidomain.duplicates import METHOD, Pair, connected
from m1.multidomain.images import SAME_PICTURE
from m1.multidomain.schema import SPLITS, MultiDomainError, write_json

SCHEMA = "mmed.duplicate_components/1"
PAIRS, IMAGES, REPORT = "pairs.jsonl", "images.jsonl", "components.json"
NO_SPLIT = "unpublished"
_WIDTH = 0.05                              # of a bar in the score distribution


def component_id(dataset: str, members: Iterable[str]) -> str:
    """Depends on the dataset and the members only, not on order, scores or other groups."""
    text = "\x1f".join((dataset, *sorted(members)))
    return "c-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _splits(names: Iterable[str]) -> dict[str, int]:
    counts = Counter(names)
    return {s: counts[s] for s in (*SPLITS, *sorted(set(counts) - set(SPLITS)))}


def score_distribution(scores: Sequence[float]) -> dict[str, Any] | None:
    """Order statistics are scores that occur (nearest rank); a bar includes its lower edge."""
    if not scores:
        return None
    ordered = sorted(scores)

    def rank(share: float) -> float:
        return ordered[max(0, math.ceil(share * len(ordered)) - 1)]

    edges = [round(SAME_PICTURE + _WIDTH * i, 2)
             for i in range(round((1 - SAME_PICTURE) / _WIDTH))]
    bars = Counter(max(0, bisect_right(edges, s) - 1) for s in ordered)
    return {"min": ordered[0], "p05": rank(0.05), "p25": rank(0.25), "median": rank(0.5),
            "p75": rank(0.75), "p95": rank(0.95), "max": ordered[-1],
            "mean": math.fsum(ordered) / len(ordered),
            "histogram": [{"from": edge, "pairs": bars[i]} for i, edge in enumerate(edges)]}


def _write_lines(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    """One JSON object per line, written as it comes; returns the file's SHA-256."""
    digest = hashlib.sha256()
    with open(path, "xb") as handle:
        for row in rows:
            line = (json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
                    + "\n").encode("utf-8")
            digest.update(line)
            handle.write(line)
    return digest.hexdigest()


def write_report(
    folder: Path, dataset: str, images: Mapping[str, Mapping[str, Any]], pairs: Sequence[Pair],
    *, largest: int = 10, examples: int = 5, method: str = METHOD,
) -> dict[str, Any]:
    """Write the three files into ``folder``, which must not hold a report yet.

    ``images`` maps every source id, tied or not, to its ``image_path``, ``image_checksum``
    and published ``split``. The return value is the content of ``components.json``.
    """
    folder = Path(folder)
    if largest < 0 or examples < 1:
        raise ValueError("largest must not be negative and examples must be at least 1")
    if unknown := {n for p in pairs for n in p[:2]} - set(images):
        raise MultiDomainError(f"a pair names an image that was not searched: {min(unknown)}")
    if existing := [f for f in (PAIRS, IMAGES, REPORT) if (folder / f).exists()]:
        raise MultiDomainError(f"{folder} already holds {existing[0]}; nothing was overwritten")
    pairs = sorted((*sorted(p[:2]), p[2]) for p in pairs)
    split = {n: row.get("split") or NO_SPLIT for n, row in images.items()}
    groups = connected(images, pairs)
    group_of, inside = {}, {}
    for members in groups:
        name = component_id(dataset, members)
        inside[name] = []
        group_of.update(dict.fromkeys(members, (name, len(members))))
    ties: Counter[str] = Counter()
    for pair in pairs:
        ties.update(pair[:2])
        inside[group_of[pair[0]][0]].append(pair)

    def described(pair: Pair) -> dict[str, Any]:
        one, other, score = pair
        return {"image_a": one, "image_b": other, "likeness": score,
                "split_a": split[one], "split_b": split[other],
                "identical_files":
                    images[one]["image_checksum"] == images[other]["image_checksum"]}

    def member(name: str) -> dict[str, Any]:
        file, _, inner = images[name]["image_path"].partition("::")
        return {"source_id": name, "file": file, "npz_member": inner or None,
                "split": split[name], "ties": ties[name]}

    def component(rank: int, members: list[str]) -> dict[str, Any]:
        name = component_id(dataset, members)
        own = inside[name]
        by_score = sorted(own, key=lambda p: (-p[2], p))
        size = len(members)
        return {
            "rank": rank, "component_id": name, "size": size,
            "splits": _splits(split[m] for m in members),
            "pairs": len(own), "possible_pairs": size * (size - 1) // 2,
            "pairs_by_split": dict(sorted(Counter(
                "-".join(sorted((split[p[0]], split[p[1]]))) for p in own).items())),
            "identical_file_pairs": sum(described(p)["identical_files"] for p in own),
            "likeness": score_distribution([p[2] for p in own]),
            "highest_pairs": [described(p) for p in by_score[:examples]],
            "lowest_pairs": [described(p) for p in by_score[::-1][:examples]],
            "members": [member(m) for m in members]}

    folder.mkdir(parents=True, exist_ok=True)
    files = {
        PAIRS: _write_lines(folder / PAIRS, (
            {**described(p), "component_id": group_of[p[0]][0]} for p in pairs)),
        IMAGES: _write_lines(folder / IMAGES, (
            {**member(n), "record_id": f"{dataset}/{n}",
             "image_checksum": images[n]["image_checksum"],
             "component_id": group_of[n][0], "component_size": group_of[n][1]}
            for n in sorted(images)))}
    tied = [g for g in groups if len(g) > 1]
    report = {
        "schema": SCHEMA, "dataset": dataset, "same_from": SAME_PICTURE, "method": method,
        "images": len(images), "splits": _splits(split.values()), "pairs": len(pairs),
        "identical_file_pairs": sum(described(p)["identical_files"] for p in pairs),
        "likeness": score_distribution([p[2] for p in pairs]),
        "components": len(groups), "components_of_two_or_more": len(tied),
        "isolated_images": len(groups) - len(tied),
        "component_sizes": [{"size": s, "components": n}
                            for s, n in sorted(Counter(map(len, groups)).items(), reverse=True)],
        "largest_components": [component(i, g) for i, g in enumerate(tied[:largest], 1)],
        "files": files}
    write_json(folder / REPORT, report)
    return report
