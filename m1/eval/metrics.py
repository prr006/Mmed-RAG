"""S7 — retrieval and classification metrics, pure stdlib, no silent NaN.

Two deliberate design choices:

1. **Every metric refuses to be undefined instead of returning NaN.** A NaN that
   flows into a table looks like a very small number to anyone skimming it; that
   is exactly the failure mode K14 exists to prevent.
2. **AUROC exists twice.** ``auroc`` is the O(n log n) rank statistic; ``auroc_pairwise``
   is the O(n^2) literal definition (count every (pos, neg) pair). G-METRICS
   originally compared us against scikit-learn, which is absent on both the
   sandbox and the target machine, so the gate now compares two *independent
   implementations of the same definition* — a stricter test, and it needs no
   dependency (amendment D29).
"""

from __future__ import annotations

from math import comb
from typing import Iterable, Sequence

from m1.data.schema import M1Error


class UndefinedMetric(M1Error):
    """The metric has no value for this input (e.g. AUROC with one class)."""


# --------------------------------------------------------------------------- #
# Retrieval metrics — each takes the *rank* of the single relevant item
# --------------------------------------------------------------------------- #
def recall_at_k(rank: int | None, k: int) -> float:
    """1.0 if the relevant item is within the top ``k``, else 0.0.

    ``rank is None`` (target absent from the pool) counts as a miss, never as an
    error: an absent target is a legitimate outcome of the corpus/test split.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if rank is None:
        return 0.0
    if rank < 1:
        raise ValueError("ranks are 1-based")
    return 1.0 if rank <= k else 0.0


def reciprocal_rank(rank: int | None, k: int | None = None) -> float:
    if rank is None:
        return 0.0
    if rank < 1:
        raise ValueError("ranks are 1-based")
    if k is not None and rank > k:
        return 0.0
    return 1.0 / rank


def mean_reciprocal_rank(ranks: Iterable[int | None], k: int | None = None) -> float:
    values = [reciprocal_rank(r, k) for r in ranks]
    if not values:
        raise UndefinedMetric("MRR over an empty query set")
    return sum(values) / len(values)


def recall_at_k_mean(ranks: Iterable[int | None], k: int) -> float:
    values = [recall_at_k(r, k) for r in ranks]
    if not values:
        raise UndefinedMetric("Recall@K over an empty query set")
    return sum(values) / len(values)


def precision_at_k(relevant: Sequence[int], k: int) -> float:
    """``|relevant in top k| / k`` — denominator is the requested ``k`` (spec §8.1)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if len(relevant) < k:
        raise ValueError(f"{len(relevant)} candidates cannot fill k={k}")
    return sum(1 for flag in relevant[:k] if flag) / k


def consistency_at_k(neighbour_labels: Sequence[int], query_label: int) -> float:
    """Fraction of the retrieved neighbours whose class equals the query's.

    This is the paper's answer-consistency notion reduced to a label: it is the
    quantity the adaptive rule is *supposed* to protect, so a higher utility at
    equal cost is the only defensible claim (X3).
    """
    if not neighbour_labels:
        raise UndefinedMetric("consistency@K needs at least one neighbour")
    return sum(1 for label in neighbour_labels if label == query_label) / len(neighbour_labels)


def knn_score(neighbour_labels: Sequence[int], k: int) -> float:
    """Positive-class fraction among the top-``k`` neighbours (the P2 scorer)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    window = list(neighbour_labels[:k])
    if not window:
        raise UndefinedMetric(f"no labelled neighbours within k={k}")
    return sum(window) / len(window)


# --------------------------------------------------------------------------- #
# Ranking quality
# --------------------------------------------------------------------------- #
def _check_scores(scores: Sequence[float], labels: Sequence[int]) -> None:
    if len(scores) != len(labels):
        raise ValueError(f"length mismatch: {len(scores)} scores vs {len(labels)} labels")
    if not scores:
        raise UndefinedMetric("AUROC over an empty set")


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Rank-based AUROC (Mann-Whitney U with mid-ranks for ties)."""
    _check_scores(scores, labels)
    n = len(scores)
    pos_idx = [i for i, y in enumerate(labels) if y == 1]
    n_pos = len(pos_idx)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise UndefinedMetric("AUROC requires both classes present")

    order = sorted(range(n), key=lambda i: float(scores[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and float(scores[order[j + 1]]) == float(scores[order[i]]):
            j += 1
        mid_rank = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = mid_rank
        i = j + 1

    rank_sum = sum(ranks[i] for i in pos_idx)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def auroc_pairwise(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Independent O(n^2) oracle: literal pairwise definition, ties worth 0.5."""
    _check_scores(scores, labels)
    pos = [float(s) for s, y in zip(scores, labels) if y == 1]
    neg = [float(s) for s, y in zip(scores, labels) if y != 1]
    if not pos or not neg:
        raise UndefinedMetric("AUROC requires both classes present")
    wins = 0.0
    for p in pos:
        for q in neg:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return wins / (len(pos) * len(neg))


# --------------------------------------------------------------------------- #
# Classification metrics (D08) — always reported next to the trivial baseline
# --------------------------------------------------------------------------- #
def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch")
    if not y_true:
        raise UndefinedMetric("accuracy over an empty set")
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)


def majority_baseline(y_true: Sequence[int]) -> float:
    """Accuracy of the constant "always predict the majority" classifier (D08/K08)."""
    if not y_true:
        raise UndefinedMetric("prevalence over an empty set")
    n_pos = sum(1 for y in y_true if y == 1)
    return max(n_pos, len(y_true) - n_pos) / len(y_true)


def prevalence(y_true: Sequence[int]) -> float:
    if not y_true:
        raise UndefinedMetric("prevalence over an empty set")
    return sum(1 for y in y_true if y == 1) / len(y_true)


def balanced_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Mean of per-class recall. Insensitive to the class balance, which is why D08
    asks for it alongside raw accuracy."""
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch")
    revivals: list[float] = []
    for cls in (0, 1):
        idx = [i for i, y in enumerate(y_true) if y == cls]
        if not idx:
            raise UndefinedMetric(f"balanced accuracy: class {cls} absent from y_true")
        revivals.append(sum(1 for i in idx if y_pred[i] == cls) / len(idx))
    return sum(revivals) / len(revivals)


def f1_score(y_true: Sequence[int], y_pred: Sequence[int], *, cls: int = 1) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
    if tp + fn == 0:
        raise UndefinedMetric(f"F1: class {cls} has no positives in y_true")
    if tp + fp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch")
    present = {cls for cls in (0, 1) if any(y == cls for y in y_true)}
    if not present:
        raise UndefinedMetric("macro-F1 over an empty set")
    return sum(f1_score(y_true, y_pred, cls=cls) for cls in sorted(present)) / len(present)


# --------------------------------------------------------------------------- #
# Cost-matched adaptive comparison (X3 / K05)
# --------------------------------------------------------------------------- #
def frontier_at(curve: dict[int, float], k_bar: float) -> float:
    """Linear interpolation of the fixed-K frontier at ``k_bar``.

    This is what makes arm-vs-baseline comparisons legal: the adaptive arm is
    scored against fixed-K *at its own mean cost*, not against a cheaper or more
    expensive fixed-K.
    """
    if not curve:
        raise UndefinedMetric("empty fixed-K frontier")
    ks = sorted(curve)
    if k_bar <= ks[0]:
        return curve[ks[0]]
    if k_bar >= ks[-1]:
        return curve[ks[-1]]
    for lo, hi in zip(ks, ks[1:]):
        if lo <= k_bar <= hi:
            span = hi - lo
            if span == 0:
                return curve[lo]
            weight = (k_bar - lo) / span
            return curve[lo] + weight * (curve[hi] - curve[lo])
    raise AssertionError("unreachable: k_bar outside the interpolated range")


def binomial_two_sided_p(b: int, c: int) -> float:
    """Exact McNemar p-value for ``b`` vs ``c`` discordant pairs (used by stats.mcnemar)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)
