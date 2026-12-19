"""S6 gate — the five adaptive-retrieval arms (G-ADAPT).

Data-free: every case is a hand-built score vector whose expected outcome was
derived by hand in the docstring. The white-box tests call the documented walk
functions directly, because that is where the science lives.
"""

from __future__ import annotations

import math
import random

from m1 import config
from m1.retrieval import adaptive, similarity

GATE = "G-ADAPT"


# --------------------------------------------------------------------------- #
# C1 — the transform must exist, be monotone, and never produce NaN
# --------------------------------------------------------------------------- #
def test_positive_transform_is_monotone_and_bounded() -> None:
    previous = -1.0
    for step in range(-100, 101):
        cos = step / 100.0
        value = similarity.positive(cos)
        assert config.EPS <= value <= 1.0 + 1e-12
        assert value > 0.0, "log() would be undefined"
        assert value > previous, "order must be preserved or Recall@K changes"
        previous = value


def test_log_gap_is_scale_invariant_and_finite_at_the_floor() -> None:
    for a, b in ((0.95, 0.90), (0.5, 0.5), (1.0, 0.001)):
        assert math.isclose(similarity.log_gap(a, b), similarity.log_gap(3 * a, 3 * b), rel_tol=1e-12)
    # both at the floor: a tie, i.e. gap 0, never NaN
    assert similarity.log_gap(-1.0, -1.0) == 0.0
    assert math.isfinite(similarity.log_gap(0.0, 0.0))


# --------------------------------------------------------------------------- #
# Arm A — the paper's consecutive-gap rule
# --------------------------------------------------------------------------- #
def test_paper_arm_truncates_immediately_at_gamma_zero() -> None:
    values = [0.95, 0.90, 0.85, 0.80, 0.75]
    k, gaps, cut = adaptive._walk_paper(values, 0.0, 5)
    assert k == 1 and cut == 0 and gaps[0] > 0.0


def test_paper_arm_never_truncates_with_a_large_gamma() -> None:
    values = [0.95, 0.90, 0.85, 0.80, 0.75]
    k, _, cut = adaptive._walk_paper(values, 1e6, 5)
    assert k == 5 and cut is None


def test_paper_arm_ties_are_not_a_cliff() -> None:
    k, gaps, cut = adaptive._walk_paper([0.5, 0.5, 0.5], 0.1, 3)
    assert k == 3 and cut is None and all(g == 0.0 for g in gaps)


# --------------------------------------------------------------------------- #
# Arm B — the released rule, and proof that it differs from the paper's
# --------------------------------------------------------------------------- #
def test_released_rule_uses_the_top_item_not_the_previous_one() -> None:
    """Cumulative distance from the best vs local consecutive gap.

    values (already S+): 1.00 0.95 0.90 0.85 0.80 0.75 0.70 0.66 0.63
    * released, tau=1.5: 1.00/0.66 = 1.515 >= 1.5  -> stop, k = 7
    * paper,  gamma=1.0: every consecutive log-gap < 0.06 < 1.0 -> k = 9
    """
    values = [1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.66, 0.63]
    k_rel, _, _ = adaptive._walk_released(values, config.TAU, 9, guard_zero=True)
    k_paper, _, _ = adaptive._walk_paper(values, 1.0, 9)
    assert k_rel == 7, k_rel
    assert k_paper == 9, k_paper
    assert k_rel != k_paper, "arms A and B must not be the same estimator"


def test_released_rule_on_signed_scores_keeps_negatives() -> None:
    """B1's documented failure mode: a negative ratio is always < tau.

    scores 0.30 0.25 -0.20 -0.60 (descending, signed)
    ratios 1.20  -1.50  -0.50  -> all < 1.5 -> keeps all four
    """
    k, gaps, _ = adaptive._walk_released([0.30, 0.25, -0.20, -0.60], config.TAU, 4, guard_zero=True)
    assert k == 4
    assert any(g < 0 for g in gaps), "the pathology must be visible in the recorded gaps"


def test_released_rule_guards_division_by_zero() -> None:
    # our guard: stop instead of crashing (deviation D-B1-GUARD)
    k, _, cut = adaptive._walk_released([0.30, 0.0], config.TAU, 2, guard_zero=True)
    assert k == 1 and cut == 0
    # without the guard the original arithmetic raises — asserted so the guard is
    # never mistaken for part of the released implementation
    try:
        adaptive._walk_released([0.30, 0.0], config.TAU, 2, guard_zero=False)
    except ZeroDivisionError:
        return
    raise AssertionError("the unguarded released rule did not raise")


# --------------------------------------------------------------------------- #
# Arms C/D and the public API contract
# --------------------------------------------------------------------------- #
def test_fixed_and_none_arms() -> None:
    cos = [0.9 - 0.05 * i for i in range(9)]
    assert adaptive.select(cos, adaptive.Policy("fixed", k=3)).k == 3
    assert adaptive.select(cos, adaptive.Policy("none")).k == config.K_MAX
    try:
        adaptive.select(cos, adaptive.Policy("fixed", k=12))
    except ValueError:
        pass
    else:
        raise AssertionError("k beyond the candidate count was accepted")


def test_fixed_arm_refuses_to_clamp_silently() -> None:
    cos = [0.9 - 0.02 * i for i in range(12)]
    try:
        adaptive.select(cos, adaptive.Policy("fixed", k=12), k_max=config.K_MAX)
    except ValueError as exc:
        assert "k_max" in str(exc)
        return
    raise AssertionError("k > k_max was silently clamped instead of raising")


def test_policy_rejects_the_undefined_combination() -> None:
    try:
        adaptive.Policy("paper", transform="raw")
    except config.ConfigError:
        return
    raise AssertionError("the paper rule was allowed on signed scores (C1)")


def test_select_rejects_unsorted_and_empty_input() -> None:
    for bad in ([0.1, 0.2], []):
        try:
            adaptive.select(bad, adaptive.Policy("paper", gamma=0.5))
        except ValueError:
            continue
        raise AssertionError(f"select accepted {bad!r}")


def test_selection_exceeded_flag() -> None:
    """A cliff is reported; a smooth tail is not.

    [0.9, 0.8, -0.5] -> S+ 0.95, 0.90, 0.25
        gap1 = log(0.95/0.90) = 0.054 < 0.5   keep
        gap2 = log(0.90/0.25) = 1.280 > 0.5   stop at k = 2
    """
    policy = adaptive.Policy("paper", gamma=0.5)
    cliff = adaptive.select([0.9, 0.8, -0.5], policy)
    assert cliff.exceeded and cliff.k == 2
    smooth = adaptive.select([0.9, 0.89, 0.88], policy)
    assert not smooth.exceeded and smooth.k == 3


# --------------------------------------------------------------------------- #
# K14 fuzz — no NaN, no out-of-range width, always a prefix
# --------------------------------------------------------------------------- #
def test_all_arms_are_well_formed_on_random_input() -> None:
    rng = random.Random(2025)
    policy_set = adaptive.arms(gamma=0.35)
    for _ in range(1500):
        n = rng.randint(5, 12)
        start = rng.uniform(-0.8, 1.0)
        cos = [max(-1.0, min(1.0, start - 0.03 * i)) for i in range(n)]
        cos.sort(reverse=True)
        for policy in policy_set:
            selection = adaptive.select(cos, policy, k_max=config.K_MAX)
            assert 1 <= selection.k <= min(config.K_MAX, n), (policy.label, selection.k, n)
            similarity.assert_finite(selection.gaps, where=policy.label)


def test_arms_are_distinct_objects_with_stable_labels() -> None:
    labels = [p.label for p in adaptive.arms(gamma=0.5)]
    assert len(set(labels)) == len(labels) == 5
    assert any(label.startswith("A-") for label in labels)
    assert any(label.startswith("B1-") for label in labels)
    assert any(label.startswith("B2-") for label in labels)


def test_fixed_frontier_curve_is_monotone_in_k() -> None:
    cos = [0.9 - 0.05 * i for i in range(9)]
    curve = adaptive.utility_fixed_curve(cos)
    keys = sorted(curve)
    assert keys == list(config.K_GRID)
    assert all(curve[keys[i]] <= curve[keys[i + 1]] + 1e-12 for i in range(len(keys) - 1))
