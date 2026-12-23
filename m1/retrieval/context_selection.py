"""Adaptive context selection on the retriever's own scale — a project change.

The paper keeps reports until the first rank where ``log(S_i / S_{i+1}) > gamma``.
:mod:`m1.retrieval.adaptive` implements that rule, and the released one, unchanged.
On raw cosines neither one is expected to select anything: when neighbouring scores
are close (simulated with steps of about 0.001), the ratio stays near 1 and nearly every
query keeps ``K_MAX``. No real scores of this encoder have been looked at yet.

A CLIP model does not use raw cosines. It multiplies them by a learned scale and
turns the result into probabilities with a softmax. Taking the paper's log-ratio of
those probabilities gives

    log(p_i / p_{i+1}) = scale * (s_i - s_{i+1})

because the softmax denominator cancels. ``scale`` is read from the checkpoint, so
the only free parameter is still ``gamma``.

``gamma`` has not been tuned on this data. The default is the one the paper-rule arm
already uses, and every run records it.
"""

from __future__ import annotations

import math
from typing import Sequence

from m1 import config
from m1.retrieval.adaptive import Policy, Selection
from m1.retrieval.similarity import assert_finite

#: Same starting value as the paper-rule arm (``Policy.gamma``); not tuned.
DEFAULT_GAMMA = Policy("paper").gamma

RULE = "keep reports until scale * (s_i - s_{i+1}) > gamma, at most k_max"


def select_context(
    scores: Sequence[float],
    *,
    scale: float,
    gamma: float = DEFAULT_GAMMA,
    k_max: int = config.K_MAX,
) -> Selection:
    """Return how many of the descending cosine ``scores`` to keep (at least one)."""
    if not scores:
        raise ValueError("cannot select from an empty candidate list")
    if k_max < 1:
        raise ValueError("k_max must be >= 1")
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale must be a positive number, got {scale!r}")
    if not (math.isfinite(gamma) and gamma >= 0):
        raise ValueError(f"gamma must be >= 0, got {gamma!r}")
    values = [float(s) for s in scores]
    assert_finite(values, where="scores")
    if any(b > a for a, b in zip(values, values[1:])):
        raise ValueError("scores must be sorted descending; got an inversion")

    limit = min(k_max, len(values))
    label = f"scaled-gap(g={gamma:g})"
    gaps: list[float] = []
    for i in range(limit - 1):
        gap = scale * (values[i] - values[i + 1])
        gaps.append(gap)
        if gap > gamma:
            return Selection(k=i + 1, policy=label, gaps=tuple(gaps), cut_index=i)
    return Selection(k=limit, policy=label, gaps=tuple(gaps), cut_index=None)
