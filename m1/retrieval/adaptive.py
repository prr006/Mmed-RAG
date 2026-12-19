"""S6 — the five adaptive-retrieval arms of D16, plus the fixed-width controls.

The arms exist because the paper's rule and the released rule are **not the same
estimator**:

* paper (§3.2): a *local* consecutive gap ``u_i = log(S_i / S_{i+1})``; keep the
  prefix until the first ``u_i > gamma``.
* released code [V]: a *cumulative* distance from the best item,
  ``S_1 / S_i < tau`` with ``tau = 1.5`` from ``scripts/*.sh``; keep while true.

They answer different questions ("is there a cliff here?" vs "how far has this
fallen from the top?"), so both are run, and both are run on raw *and* on
positivity-corrected scores. That is the whole point of arm B1 vs B2.

Arm map (D16)
-------------
A   paper equation, positive scores        -> the paper-faithful candidate
B1  released rule, raw signed scores       -> the failure mode, documented
B2  released rule, positive scores         -> the fair version of B1
C   fixed top-K, K in {1, 3, 5, 9}         -> the baseline the paper never reports
D   no truncation == C with K = K_MAX      -> the control for "does truncation help"

Every arm returns a *prefix* of the descending score order. No arm may reorder,
skip, or widen: ``1 <= k <= k_max`` always.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from m1 import config
from m1.retrieval import similarity

Transform = Literal["positive", "raw"]
Kind = Literal["paper", "released", "fixed", "none"]


@dataclass(frozen=True, slots=True)
class Policy:
    """A declarative retrieval-truncation policy. Fully serialisable for manifests."""

    kind: Kind
    transform: Transform = "positive"
    gamma: float = 0.5
    tau: float = config.TAU
    k: int | None = None
    name: str = ""

    def __post_init__(self) -> None:
        if self.kind == "fixed" and self.k is None:
            raise config.ConfigError("fixed policy requires k")
        if self.kind == "paper" and self.transform != "positive":
            raise config.ConfigError(
                "the paper's rule is undefined on signed scores (C1); "
                "use transform='positive'"
            )

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        if self.kind == "fixed":
            return f"C-fixed{self.k}"
        if self.kind == "none":
            return f"D-none{self.k}"
        return f"{self.kind.upper()}-{self.transform}"


@dataclass(frozen=True, slots=True)
class Selection:
    """Outcome of applying one policy to one descending score list."""

    k: int
    policy: str
    gaps: tuple[float, ...] = ()
    cut_index: int | None = None   # 0-based position where the walk stopped

    @property
    def exceeded(self) -> bool:
        return self.cut_index is not None


def arms(gamma: float, *, k_max: int = config.K_MAX, tau: float = config.TAU) -> list[Policy]:
    """The pre-registered arm set for a fixed (gamma, k_max)."""
    return [
        Policy("paper", "positive", gamma=gamma, name=f"A-paper(g={gamma:g})"),
        Policy("released", "raw", tau=tau, name=f"B1-released-raw(tau={tau:g})"),
        Policy("released", "positive", tau=tau, name=f"B2-released-pos(tau={tau:g})"),
        Policy("fixed", k=config.PRIMARY_K, name=f"C-fixed{config.PRIMARY_K}"),
        Policy("none", k=k_max, name=f"D-none{k_max}"),
    ]


def _walk_paper(values: Sequence[float], gamma: float, k_max: int) -> tuple[int, list[float], int | None]:
    gaps: list[float] = []
    limit = min(k_max, len(values))
    for i in range(limit - 1):
        gap = similarity.log_gap(values[i], values[i + 1])
        gaps.append(gap)
        if gap > gamma:
            return i + 1, gaps, i
    return limit, gaps, None


def _walk_released(
    values: Sequence[float], tau: float, k_max: int, *, guard_zero: bool
) -> tuple[int, list[float], int | None]:
    """Keep while ``values[0] / values[i] < tau``.

    ``guard_zero`` is our addition, not the original's behaviour: the released
    arithmetic divides by ``S_i`` and raises ``ZeroDivisionError`` when a cosine
    lands exactly on 0.0. We stop instead, and the deviation is recorded as
    D-B1-GUARD. With ``guard_zero=False`` the raw arm can crash — which the test
    suite asserts, so the guard is never mistaken for part of the original.
    """
    gaps: list[float] = []
    limit = min(k_max, len(values))
    if limit <= 1:
        return limit, gaps, None
    top = values[0]
    for i in range(1, limit):
        denom = values[i]
        if denom == 0:
            if denominator_ok(guard_zero):
                return i, gaps, i - 1
            raise ZeroDivisionError(
                "released rule divides by S_i, which is exactly 0.0 here; "
                "the original implementation has no guard (D-B1-GUARD)"
            )
        ratio = top / denom
        gaps.append(ratio)
        if not (ratio < tau):
            return i, gaps, i - 1
    return limit, gaps, None


def denominator_ok(guard_zero: bool) -> bool:
    """Trivial helper kept so the ``guard_zero=False`` path is explicit at each site."""
    return guard_zero


def select(
    scores: Sequence[float],
    policy: Policy,
    *,
    k_max: int = config.K_MAX,
    guard_zero: bool = True,
) -> Selection:
    """Apply ``policy`` to descending ``scores`` and return the prefix width."""
    if not scores:
        raise ValueError("cannot select from an empty candidate list")
    if k_max < 1:
        raise ValueError("k_max must be >= 1")
    for a, b in zip(scores, scores[1:]):
        if b > a:
            raise ValueError("scores must be sorted descending; got an inversion")

    if policy.transform == "positive":
        values: Sequence[float] = similarity.positive_many(scores)
    else:
        values = [float(s) for s in scores]

    if policy.kind == "paper":
        k, gaps, cut = _walk_paper(values, policy.gamma, k_max)
    elif policy.kind == "released":
        k, gaps, cut = _walk_released(values, policy.tau, k_max, guard_zero=guard_zero)
    elif policy.kind == "fixed":
        assert policy.k is not None
        if policy.k < 1:
            raise ValueError("k must be >= 1")
        if policy.k > len(scores):
            raise ValueError(f"k={policy.k} exceeds {len(scores)} candidates")
        if policy.k > k_max:
            # never clamp silently: a K larger than K_MAX means the caller and the
            # pre-registered comparison width disagree, which is a config bug (X-C5)
            raise ValueError(f"k={policy.k} exceeds k_max={k_max}; refusing to clamp")
        k, gaps, cut = policy.k, [], None
    elif policy.kind == "none":
        k, gaps, cut = min(k_max, len(scores)), [], None
    else:  # pragma: no cover - guarded by the Literal type
        raise ValueError(f"unknown policy kind {policy.kind!r}")

    if not 1 <= k <= min(k_max, len(scores)):  # invariant, asserted not assumed
        raise AssertionError(f"arm {policy.label} produced k={k} outside [1, {min(k_max, len(scores))}]")
    similarity.assert_finite(gaps, where=f"gaps[{policy.label}]")
    return Selection(k=k, policy=policy.label, gaps=tuple(gaps), cut_index=cut)


def truncate(scores: Sequence[float], policy: Policy, **kwargs) -> int:
    """Convenience wrapper: the width only."""
    return select(scores, policy, **kwargs).k


def utility_fixed_curve(
    scores: Sequence[float], k_max: int = config.K_MAX, ks: Sequence[int] = config.K_GRID
) -> dict[int, float]:
    """Fixed-K *neighbour score sums*, i.e. the y-axis of the spec's Pareto plot.

    Reported per query so X3's cost-matched comparison can interpolate a frontier
    at the adaptive arm's own mean k̄ instead of comparing unequal costs.
    """
    out: dict[int, float] = {}
    for k in ks:
        if k > len(scores):
            continue
        out[k] = float(sum(scores[:k]))
    return out
