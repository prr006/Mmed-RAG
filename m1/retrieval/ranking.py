"""Deterministic ranking primitives (C8: stable tie-breaking).

Ties matter here: cosines are fp32 and collisions are real, especially for the
zero-shot arm on near-duplicate images. The rule is fixed and documented: equal
scores are ordered by **ascending item id**, never by discovery order, so two
runs on differently-ordered inputs produce the same ranking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True, slots=True)
class Ranked:
    """One candidate after ranking, with its 1-based rank and stable identity."""

    item_id: int
    score: float
    rank: int


def rank_candidates(
    item_ids: Sequence[int], scores: Sequence[float]
) -> list[Ranked]:
    """Sort descending by score, breaking ties by ascending ``item_id``."""
    if len(item_ids) != len(scores):
        raise ValueError(f"length mismatch: {len(item_ids)} ids vs {len(scores)} scores")
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), int(item_ids[i])))
    return [Ranked(item_id=int(item_ids[i]), score=float(scores[i]), rank=r + 1) for r, i in enumerate(order)]


def top_k(ranked: Sequence[Ranked], k: int) -> list[Ranked]:
    if k < 1:
        raise ValueError("k must be >= 1")
    return list(ranked[:k])


def rank_of(ranked: Sequence[Ranked], target_id: int) -> int | None:
    """1-based rank of ``target_id``, or ``None`` if it is absent from the pool."""
    for row in ranked:
        if row.item_id == target_id:
            return row.rank
    return None


def neighbour_labels(
    ranked: Sequence[Ranked], labels: dict[int, int], k: int
) -> list[int]:
    """Labels of the top-``k`` neighbours, skipping ids with no label."""
    out: list[int] = []
    for row in ranked:
        if row.rank > k:
            break
        if row.item_id in labels:
            out.append(int(labels[row.item_id]))
    return out
