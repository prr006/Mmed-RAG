"""S8 gate — gamma sweep, cost-matched selection, freeze-before-test (G-FREEZE).

The scientific content is the *selection rule* and the *provenance guard*, so both
are tested directly rather than through a long end-to-end path.
"""

from __future__ import annotations

import dataclasses
import math

from m1 import config
from m1.eval import gamma as G
from m1.eval.gamma import FreezeError, GammaRow, QueryCase, SweepResult
from m1.tests import s8_fixtures as fx

GATE = "G-FREEZE"


def _row(gamma: float, mean_k: float, utility: float, excess: float, n: int = 10) -> GammaRow:
    return GammaRow(gamma=gamma, mean_k=mean_k, mean_utility=utility, n_evaluated=n, excess=excess)


# --------------------------------------------------------------------------- #
# The selection rule: cost-matched, not raw utility
# --------------------------------------------------------------------------- #
def test_selection_prefers_excess_over_raw_utility() -> None:
    """Row 1 has the higher utility but pays for it; row 2 wins once cost is priced."""
    rows = (_row(0.05, 1.0, 0.99, 0.04), _row(0.50, 5.0, 0.98, 0.08))
    result = SweepResult(
        grid=(0.05, 0.50),
        rows=rows,
        fixed_curve={1: 0.95, 5: 0.90},
        n_cases=10,
        selection_rule="cost_matched",
        provenance="cv",
    )
    assert max(result.rows, key=lambda r: r.mean_utility).gamma == 0.05
    assert result.selected_gamma == 0.50, "raw-utility argmax must not be the selection rule"


def test_ties_break_deterministically() -> None:
    equal_excess = (
        _row(0.20, 1.0, 0.90, 0.05),
        _row(0.40, 3.0, 0.90, 0.05),
    )
    result = SweepResult((0.2, 0.4), equal_excess, {1: 0.85, 3: 0.85}, 10, "cost_matched", "cv")
    assert result.selected_gamma == 0.20, "equal excess ⇒ cheaper mean_k wins"

    same_cost = (
        _row(0.35, 4.0, 0.90, 0.05),
        _row(0.20, 4.0, 0.90, 0.05),
    )
    result = SweepResult((0.35, 0.20), same_cost, {1: 0.85, 5: 0.85}, 10, "cost_matched", "cv")
    assert result.selected_gamma == 0.20, "equal excess and cost ⇒ smaller gamma wins"


# --------------------------------------------------------------------------- #
# Sweep mechanics
# --------------------------------------------------------------------------- #
def test_sweep_covers_the_pre_registered_grid_in_order() -> None:
    result = G.sweep_gamma(fx.sample_cases())
    assert tuple(r.gamma for r in result.rows) == config.GAMMA_GRID
    assert result.n_cases == 12
    assert result.provenance == "cv"
    assert all(math.isfinite(r.mean_utility) and math.isfinite(r.excess) for r in result.rows)
    assert all(1.0 <= r.mean_k <= config.K_MAX for r in result.rows)


def test_wider_gamma_never_truncates_earlier() -> None:
    result = G.sweep_gamma(fx.sample_cases())
    widths = [r.mean_k for r in result.rows]
    assert widths == sorted(widths), f"mean_k must be non-decreasing in gamma, got {widths}"


def test_fixed_curve_is_reported_alongside() -> None:
    result = G.sweep_gamma(fx.sample_cases())
    assert set(result.fixed_curve) == set(config.K_GRID)
    assert all(0.0 <= v <= 1.0 for v in result.fixed_curve.values())


def test_table_and_render_mark_the_choice() -> None:
    result = G.sweep_gamma(fx.sample_cases())
    table = result.table()
    assert len(table) == len(config.GAMMA_GRID)
    assert all(len(row) == 4 for row in table)
    rendered = result.render()
    assert rendered.count("*") == 1
    assert "fixed-K frontier" in rendered


def test_partially_labelled_cases_are_counted_not_hidden() -> None:
    cases = fx.sample_cases()
    cases[0] = QueryCase(item_ids=cases[0].item_ids, scores=cases[0].scores, labels={}, query_label=1)
    result = G.sweep_gamma(cases)
    assert any(row.n_evaluated == len(cases) - 1 for row in result.rows)


def test_unlabelled_sweep_is_refused() -> None:
    cases = fx.sample_cases(n=3)
    blanked = [QueryCase(c.item_ids, c.scores, {}, 1) for c in cases]
    try:
        G.sweep_gamma(blanked)
    except FreezeError as exc:
        assert "labelled" in str(exc)
        return
    raise AssertionError("a sweep with no labelled neighbours produced numbers")


def test_invalid_sweep_configurations_are_refused() -> None:
    cases = fx.sample_cases(n=4)
    for kwargs, needle in (
        ({"cases": []}, "no query cases"),
        ({"cases": cases, "grid": ()}, "empty gamma grid"),
        ({"cases": cases, "grid": (-0.5,)}, "finite and >= 0"),
        ({"cases": cases, "k_max": 0}, "fits every case"),
    ):
        payload = dict(kwargs)
        try:
            G.sweep_gamma(payload.pop("cases"), **payload)
        except FreezeError as exc:
            assert needle in str(exc), (needle, str(exc))
            continue
        raise AssertionError(f"sweep accepted {kwargs}")


def test_query_case_validation() -> None:
    """Invalid cases are refused at construction — earlier than any caller can use them."""
    good = fx.sample_cases(n=1)[0]
    attempts = (
        (lambda: QueryCase(good.item_ids, tuple(reversed(good.scores)), good.labels, 1), "descending"),
        (lambda: QueryCase((1, 2), (0.9,), {1: 1}, 1), "ids vs"),
        (lambda: QueryCase((), (), {}, 1), "at least one candidate"),
        (lambda: QueryCase(good.item_ids, good.scores, good.labels, 7), "0/1"),
    )
    for build, needle in attempts:
        try:
            build()
        except FreezeError as exc:
            assert needle in str(exc), (needle, str(exc))
            continue
        raise AssertionError(f"QueryCase accepted an invalid case ({needle})")


def test_non_finite_scores_are_refused() -> None:
    try:
        QueryCase((1, 2), (1.0, float("nan")), {1: 1, 2: 0}, 1)
    except (FreezeError, ValueError) as exc:
        assert "non-finite" in str(exc)
        return
    raise AssertionError("a NaN score was accepted into a query case")


def test_utility_function_is_pluggable() -> None:
    """M2 may want answer accuracy instead of neighbour consistency; the seam is public."""
    cases = fx.sample_cases(n=6)
    constant = G.sweep_gamma(cases, utility=lambda case, k: 1.0)
    assert all(abs(row.mean_utility - 1.0) < 1e-12 for row in constant.rows)

    def cliff(case, k):          # an artificial utility that prefers k == 3
        return 1.0 if k == 3 else 0.0

    shaped = G.sweep_gamma(cases, utility=cliff)
    # mean over cases, so a per-case 0/1 utility yields a fraction between the two
    assert all(0.0 <= row.mean_utility <= 1.0 for row in shaped.rows)
    assert max(row.mean_utility for row in shaped.rows) > min(row.mean_utility for row in shaped.rows)
    try:
        G.sweep_gamma(cases, utility="not callable")
    except FreezeError as exc:
        assert "callable" in str(exc)
        return
    raise AssertionError("a non-callable utility was accepted")


# --------------------------------------------------------------------------- #
# Provenance guard: CV only (D12/K11)
# --------------------------------------------------------------------------- #
def test_only_cv_provenance_is_allowed() -> None:
    cases = fx.sample_cases(n=3)
    for forbidden in ("test", "validation", "val", "train"):
        try:
            G.sweep_gamma(cases, provenance=forbidden)
        except FreezeError as exc:
            assert forbidden in str(exc) or "cross-validation" in str(exc)
            continue
        raise AssertionError(f"a sweep on {forbidden!r} data was allowed")
    assert G.sweep_gamma(cases, provenance="cv").provenance == "cv"


# --------------------------------------------------------------------------- #
# Freezing
# --------------------------------------------------------------------------- #
def test_freeze_is_deterministic_and_verifiable() -> None:
    cases = fx.sample_cases()
    first = G.freeze_gamma(G.sweep_gamma(cases), cv_folds=(0, 1, 2, 3, 4))
    second = G.freeze_gamma(G.sweep_gamma(cases), cv_folds=(0, 1, 2, 3, 4))
    assert first.digest == second.digest, "a freeze must not depend on anything but its inputs"
    assert len(first.digest) == 64
    G.verify_freeze(first)
    assert "γ=" in first.summary()


def test_edited_freeze_is_detected() -> None:
    freeze = fx.sample_freeze()
    tampered = dataclasses.replace(freeze, gamma=freeze.gamma + 0.01)
    try:
        G.verify_freeze(tampered)
    except FreezeError as exc:
        assert "edited" in str(exc)
        return
    raise AssertionError("a freeze whose gamma was changed still verified")


def test_freeze_requires_named_cv_folds() -> None:
    result = G.sweep_gamma(fx.sample_cases())
    for folds, needle in (((), "name the folds"), ((0, 0), "duplicate"), ((0, 7), "outside")):
        try:
            G.freeze_gamma(result, cv_folds=folds)
        except FreezeError as exc:
            assert needle in str(exc), (needle, str(exc))
            continue
        raise AssertionError(f"freeze accepted folds={folds}")


def test_freeze_source_must_match_the_sweep() -> None:
    result = G.sweep_gamma(fx.sample_cases())
    try:
        G.freeze_gamma(result, cv_folds=(0,), source="test")
    except FreezeError:
        pass
    else:
        raise AssertionError("a freeze was taken from test provenance")


def test_test_evaluation_is_blocked_without_a_freeze() -> None:
    try:
        G.assert_test_allowed(None)
    except FreezeError as exc:
        assert "not been frozen" in str(exc)
    else:
        raise AssertionError("test evaluation was allowed without a freeze")
    freeze = fx.sample_freeze()
    assert G.assert_test_allowed(freeze) is freeze
