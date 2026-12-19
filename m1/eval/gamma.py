"""S8 — gamma sweep, cost-matched selection, and freeze-before-test (D12, D13, K12).

The sweep answers one question: **at what truncation threshold does retrieval stop
being worth its cost?** It is deliberately *not* a search for the highest utility —
a policy that returns 1 neighbour will usually look "consistent", so raw utility
rewards being cheap. Selection therefore maximises the **excess over the fixed-K
frontier at the policy's own mean cost** (X3/D13):

    excess(γ) = mean_utility(γ) − frontier_at(mean_k(γ))

Three guards make the result usable:

* ``provenance`` must be ``"cv"``. ``"test"`` and ``"validation"`` are refused
  outright (D12/K11), so a sweep cannot be run on data it is supposed to predict.
* a :class:`GammaFreeze` carries a SHA-256 over its own payload, so the γ that was
  selected is evident in every downstream manifest and an edited freeze is visible.
* ``assert_test_allowed`` refuses test evaluation when no freeze exists.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

from m1 import config
from m1.data.schema import M1Error
from m1.eval import metrics
from m1.retrieval import adaptive
from m1.retrieval.similarity import assert_finite


class FreezeError(M1Error):
    """A sweep, a freeze, or a test-evaluation precondition is being violated."""


@dataclass(frozen=True, slots=True)
class QueryCase:
    """One query's candidates, already sorted by descending score.

    ``labels`` may be partial: unlabelled candidates are skipped for utility but
    still occupy rank positions, exactly as they will at evaluation time.
    """

    item_ids: tuple[int, ...]
    scores: tuple[float, ...]
    labels: Mapping[int, int]
    query_label: int

    def __post_init__(self) -> None:
        if len(self.item_ids) != len(self.scores):
            raise FreezeError(f"{len(self.item_ids)} ids vs {len(self.scores)} scores")
        if not self.item_ids:
            raise FreezeError("a query case needs at least one candidate")
        if any(b > a for a, b in zip(self.scores, self.scores[1:])):
            raise FreezeError("scores must be sorted descending")
        assert_finite(self.scores, where="QueryCase.scores")
        if self.query_label not in (0, 1):
            raise FreezeError(f"query_label must be 0/1, got {self.query_label!r}")

    def labelled_prefix(self, k: int) -> list[int]:
        return [int(self.labels[i]) for i in self.item_ids[:k] if i in self.labels]


@dataclass(frozen=True, slots=True)
class GammaRow:
    gamma: float
    mean_k: float
    mean_utility: float
    n_evaluated: int
    excess: float


@dataclass(frozen=True, slots=True)
class SweepResult:
    grid: tuple[float, ...]
    rows: tuple[GammaRow, ...]
    fixed_curve: dict[int, float]
    n_cases: int
    selection_rule: str
    provenance: str

    @property
    def selected(self) -> GammaRow:
        best = max(self.rows, key=_selection_key)
        return best

    @property
    def selected_gamma(self) -> float:
        return self.selected.gamma

    def table(self) -> list[tuple[float, float, float, float]]:
        return [(r.gamma, r.mean_k, r.mean_utility, r.excess) for r in self.rows]

    def render(self) -> str:
        lines = [f"{'gamma':>6} {'mean_k':>7} {'utility':>8} {'excess':>8}"]
        for row in self.rows:
            mark = "*" if row.gamma == self.selected_gamma else " "
            lines.append(f"{row.gamma:>6.2f} {row.mean_k:>7.2f} {row.mean_utility:>8.4f} {row.excess:>+8.4f}{mark}")
        frontier = ", ".join(f"K={k}:{v:.4f}" for k, v in sorted(self.fixed_curve.items()))
        lines.append(f"fixed-K frontier: {frontier}")
        return "\n".join(lines)


def _selection_key(row: GammaRow) -> tuple[float, float, float, float]:
    """Highest excess wins; ties prefer higher utility, then lower cost, then lower γ."""
    return (row.excess, row.mean_utility, -row.mean_k, -row.gamma)


def _check_provenance(provenance: str) -> str:
    if provenance in config.FORBIDDEN_SWEEP_PROVENANCE:
        raise FreezeError(
            f"a gamma sweep may not use {provenance!r} data (D12): the threshold must be "
            "chosen on cross-validation folds only"
        )
    if provenance != config.SWEEP_PROVENANCE:
        raise FreezeError(f"provenance must be {config.SWEEP_PROVENANCE!r}, got {provenance!r}")
    return provenance


#: A utility maps ``(case, k)`` to a score in [0, 1], or ``None`` when the case
#: cannot be scored (e.g. no labelled neighbour in range).
UtilityFn = Callable[[QueryCase, int], "float | None"]


def consistency_utility(case: QueryCase, k: int) -> float | None:
    """Default utility: agreement between the top-k neighbour labels and the query.

    This is the P3 quantity the adaptive rule is supposed to protect. It is the
    *default*, not a hard-coded truth: ``sweep_gamma(utility=...)`` accepts any
    callable, so M2 can sweep γ against downstream answer accuracy without touching
    this module. Whatever function is used must be fixed before the freeze, because
    the choice of utility is part of the frozen decision.
    """
    labels = case.labelled_prefix(k)
    if not labels:
        return None
    return metrics.consistency_at_k(labels, case.query_label)


def _fixed_curve(
    cases: Sequence[QueryCase], ks: Iterable[int], k_max: int, utility: UtilityFn
) -> dict[int, float]:
    usable = [k for k in ks if 1 <= k <= k_max and all(len(c.item_ids) >= k for c in cases)]
    if not usable:
        raise FreezeError(f"no fixed-K value in {list(ks)} fits every case within k_max={k_max}")
    curve: dict[int, float] = {}
    for k in usable:
        values = [u for u in (utility(c, k) for c in cases) if u is not None]
        if not values:
            raise FreezeError(f"no labelled neighbours at K={k}; the sweep has nothing to measure")
        curve[int(k)] = sum(values) / len(values)
    return curve


def sweep_gamma(
    cases: Sequence[QueryCase],
    *,
    grid: Sequence[float] = config.GAMMA_GRID,
    k_max: int = config.K_MAX,
    ks: Sequence[int] = config.K_GRID,
    provenance: str = config.SWEEP_PROVENANCE,
    selection_rule: str = "cost_matched",
    utility: UtilityFn = consistency_utility,
) -> SweepResult:
    """Evaluate every γ in ``grid`` and pick one by the cost-matched rule."""
    _check_provenance(provenance)
    if not callable(utility):
        raise FreezeError("utility must be callable")
    if not cases:
        raise FreezeError("no query cases to sweep over")
    if not grid:
        raise FreezeError("empty gamma grid")
    for gamma in grid:
        if not math.isfinite(gamma) or gamma < 0:
            raise FreezeError(f"gamma must be finite and >= 0, got {gamma!r}")

    curve = _fixed_curve(cases, ks, k_max, utility)
    rows: list[GammaRow] = []
    for gamma in grid:
        policy = adaptive.Policy("paper", "positive", gamma=float(gamma))
        widths: list[int] = []
        utilities: list[float] = []
        for case in cases:
            selection = adaptive.select(case.scores, policy, k_max=k_max)
            widths.append(selection.k)
            value = utility(case, selection.k)
            if value is not None:
                utilities.append(value)
        if not utilities:
            raise FreezeError(f"gamma={gamma}: every case lacked labelled neighbours")
        mean_k = sum(widths) / len(widths)
        mean_utility = sum(utilities) / len(utilities)
        rows.append(
            GammaRow(
                gamma=float(gamma),
                mean_k=mean_k,
                mean_utility=mean_utility,
                n_evaluated=len(utilities),
                excess=mean_utility - metrics.frontier_at(curve, mean_k),
            )
        )

    return SweepResult(
        grid=tuple(float(g) for g in grid),
        rows=tuple(rows),
        fixed_curve=curve,
        n_cases=len(cases),
        selection_rule=selection_rule,
        provenance=provenance,
    )


# --------------------------------------------------------------------------- #
# Freezing
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class GammaFreeze:
    gamma: float
    grid: tuple[float, ...]
    selection_rule: str
    provenance: str
    cv_folds: tuple[int, ...]
    n_cases: int
    digest: str
    rows: tuple[tuple[float, float, float, float], ...] = ()

    def summary(self) -> str:
        folds = ",".join(str(f) for f in self.cv_folds)
        return f"GammaFreeze(γ={self.gamma:g} from {self.provenance} folds[{folds}], digest {self.digest[:12]}…)"


def _freeze_payload(
    gamma: float,
    grid: Sequence[float],
    selection_rule: str,
    provenance: str,
    cv_folds: Sequence[int],
    n_cases: int,
    rows: Sequence[Sequence[float]],
) -> bytes:
    payload = {
        "gamma": float(gamma),
        "grid": [float(g) for g in grid],
        "selection_rule": selection_rule,
        "provenance": provenance,
        "cv_folds": [int(f) for f in cv_folds],
        "n_cases": int(n_cases),
        "rows": [[float(x) for x in row] for row in rows],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def freeze_gamma(result: SweepResult, *, cv_folds: Sequence[int], source: str = "cv") -> GammaFreeze:
    """Turn a sweep into an immutable, digest-carrying decision."""
    _check_provenance(source)
    if result.provenance != source:
        raise FreezeError(f"freeze source {source!r} does not match the sweep provenance {result.provenance!r}")
    folds = tuple(sorted(int(f) for f in cv_folds))
    if not folds:
        raise FreezeError("a freeze must name the folds it was selected on")
    if len(set(folds)) != len(folds):
        raise FreezeError(f"duplicate folds in freeze: {folds}")
    if any(not 0 <= f < config.N_FOLDS for f in folds):
        raise FreezeError(f"folds {folds} outside 0..{config.N_FOLDS - 1}")
    if result.selected.n_evaluated != result.n_cases:
        # not fatal, but it must be visible: a partially labelled sweep is weaker evidence
        pass

    rows = result.table()
    digest = hashlib.sha256(
        _freeze_payload(result.selected_gamma, result.grid, result.selection_rule, result.provenance, folds, result.n_cases, rows)
    ).hexdigest()
    return GammaFreeze(
        gamma=result.selected_gamma,
        grid=result.grid,
        selection_rule=result.selection_rule,
        provenance=result.provenance,
        cv_folds=folds,
        n_cases=result.n_cases,
        digest=digest,
        rows=tuple(rows),
    )


def verify_freeze(freeze: GammaFreeze) -> None:
    """Recompute the digest from the freeze's own fields; refuse an edited record."""
    expected = hashlib.sha256(
        _freeze_payload(
            freeze.gamma, freeze.grid, freeze.selection_rule, freeze.provenance,
            freeze.cv_folds, freeze.n_cases, freeze.rows,
        )
    ).hexdigest()
    if expected != freeze.digest:
        raise FreezeError(
            "freeze digest does not match its payload — the record was edited after "
            f"selection (expected {expected[:12]}…, found {freeze.digest[:12]}…)"
        )


def assert_test_allowed(freeze: GammaFreeze | None, *, stage: str = "test_eval") -> GammaFreeze:
    """The gate in front of the test set (K02/K12)."""
    if freeze is None:
        raise FreezeError(f"{stage} refused: gamma has not been frozen on cross-validation data")
    verify_freeze(freeze)
    _check_provenance(freeze.provenance)
    return freeze
