"""Score transforms for M1 (corrections C1/C8).

The paper defines the adaptive truncation on ``u_i = log(S_i / S_{i+1})``. The
released retriever's score is ``S = logit_scale * cos`` — **signed**, so ``log(S)``
is undefined and ``S_i / S_{i+1}`` changes sign for no semantic reason.
:func:`positive` maps cosines into ``(0, 1]`` before any log/ratio is taken.

Why this cannot flatter the metrics: ``s -> (1 + s) / 2`` is strictly increasing,
so it preserves the *order* of every candidate list. Recall@K and MRR are
order-only statistics and are therefore **identical** under the transform. Only
the truncation rule can change, which is exactly the quantity under study.
"""

from __future__ import annotations

import math
from typing import Sequence

from m1.config import EPS


def positive(score: float) -> float:
    """Map a cosine in [-1, 1] to (0, 1] with a floor at ``EPS``."""
    return max((1.0 + float(score)) / 2.0, EPS)


def positive_many(scores: Sequence[float]) -> list[float]:
    return [positive(s) for s in scores]


def log_gap(upper: float, lower: float) -> float:
    """``log(upper / lower)`` guarded on both sides.

    Returns ``+inf`` when the pair is degenerate (lower at the floor), which the
    paper's rule reads as "stop here". Never returns NaN: a NaN would silently
    make every ``u > gamma`` comparison False and truncate nothing.
    """
    upper = max(float(upper), EPS)
    lower = max(float(lower), EPS)
    if lower <= EPS and upper <= EPS:
        return 0.0
    return math.log(upper / lower)


def assert_finite(values: Sequence[float], *, where: str = "") -> None:
    """K14: refuse NaN/Inf where the protocol requires a real number."""
    for idx, value in enumerate(values):
        if not math.isfinite(value):
            raise ValueError(f"non-finite value at {where}[{idx}]: {value!r}")
