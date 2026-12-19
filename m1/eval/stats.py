"""S7 — uncertainty and multiplicity, pure stdlib.

Everything here is deterministic given a seed, because K12 and D21 forbid any
resampling that could differ between the run that produces a number and the run
that reproduces it.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Sequence

from m1 import config
from m1.data.schema import M1Error


class StatsError(M1Error):
    """A statistic cannot be computed as requested."""


#: Two-sided 95% t critical values. df > 10 uses the df=30 value as a documented
#: conservative stand-in (only ever reached by the k_max=15 sweep, D14).
_T975: dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
}


def t_critical_95(df: int) -> float:
    if df < 1:
        raise StatsError("t distribution needs df >= 1")
    if df in _T975:
        return _T975[df]
    return 2.042 if df <= 30 else 1.96


@dataclass(frozen=True, slots=True)
class Interval:
    point: float
    low: float
    high: float
    n: int
    method: str


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float],
    *,
    n_resamples: int = config.N_RESAMPLES,
    alpha: float = config.ALPHA,
    seed: int = config.EVAL_SEED,
    clusters: Sequence[int] | None = None,
    method: str = "percentile",
) -> Interval:
    """Percentile bootstrap over queries, or over *clusters* of queries.

    ``clusters`` implements the fold-block bootstrap required by X-C8: when each
    query belongs to a CV fold, resampling queries independently would ignore the
    correlation inside a fold and understate the interval.
    """
    if not values:
        raise StatsError("bootstrap over an empty sample")
    if n_resamples < 1:
        raise StatsError("n_resamples must be >= 1")
    point = statistic(values)

    rng = random.Random(seed)
    draws: list[float] = []
    if clusters is None:
        n = len(values)
        for _ in range(n_resamples):
            sample = [values[rng.randrange(n)] for _ in range(n)]
            draws.append(statistic(sample))
    else:
        if len(clusters) != len(values):
            raise StatsError("clusters must align with values")
        groups: dict[int, list[float]] = {}
        for value, cluster in zip(values, clusters):
            groups.setdefault(int(cluster), []).append(value)
        keys = list(groups)
        if len(keys) < 2:
            raise StatsError("cluster bootstrap needs at least two clusters")
        for _ in range(n_resamples):
            chosen = [keys[rng.randrange(len(keys))] for _ in keys]
            sample = [v for key in chosen for v in groups[key]]
            draws.append(statistic(sample))

    draws.sort()
    lo_idx = max(0, min(len(draws) - 1, int(round((alpha / 2) * len(draws))) - 1))
    hi_idx = max(0, min(len(draws) - 1, int(round((1 - alpha / 2) * len(draws))) - 1))
    return Interval(point=point, low=draws[lo_idx], high=draws[hi_idx], n=len(values), method=method)


def mean(values: Sequence[float]) -> float:
    if not values:
        raise StatsError("mean of an empty sample")
    return sum(values) / len(values)


def paired_delta(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """Per-query ``a - b``. Paired by construction; a length mismatch is a bug."""
    if len(a) != len(b):
        raise StatsError(f"paired comparison needs equal lengths, got {len(a)} and {len(b)}")
    return [float(x) - float(y) for x, y in zip(a, b)]


def fold_t_interval(per_fold_deltas: Sequence[float]) -> Interval:
    """Mean delta across folds with a t interval on the fold estimates (X-C8 primary).

    This is the honest uncertainty for "model trained on fold f vs baseline" when
    five different models contribute one estimate each: the unit of replication is
    the fold, not the query.
    """
    n = len(per_fold_deltas)
    if n < 2:
        raise StatsError("a t interval needs at least two folds")
    m = mean(per_fold_deltas)
    var = sum((d - m) ** 2 for d in per_fold_deltas) / (n - 1)
    se = math.sqrt(var / n)
    crit = t_critical_95(n - 1)
    return Interval(point=m, low=m - crit * se, high=m + crit * se, n=n, method=f"t(df={n - 1})")


def mcnemar(b: int, c: int) -> tuple[float, float]:
    """Exact two-sided McNemar. Returns ``(statistic, p)``; ``statistic`` is the
    chi-square with continuity correction, reported for continuity with the paper
    tables, while the decision uses the exact ``p``."""
    from m1.eval.metrics import binomial_two_sided_p

    total = b + c
    if total == 0:
        return 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / total
    return max(chi2, 0.0), binomial_two_sided_p(b, c)


def holm(pvalues: Sequence[float], *, alpha: float = config.ALPHA) -> list[bool]:
    """Holm step-down. Returns rejection flags in the input order (K06)."""
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    rejected = [False] * m
    for rank, idx in enumerate(order):
        threshold = alpha / (m - rank)
        if pvalues[idx] <= threshold:
            rejected[idx] = True
        else:
            break
    return rejected


def standardized_difference(a: Sequence[float], b: Sequence[float]) -> float:
    """|mean_a - mean_b| / pooled SD — the K09 representation check, no scipy needed."""
    if len(a) < 2 or len(b) < 2:
        raise StatsError("standardized difference needs >= 2 observations per group")
    ma, mb = mean(a), mean(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    pooled = math.sqrt((va + vb) / 2)
    if pooled == 0:
        return 0.0
    return abs(ma - mb) / pooled
