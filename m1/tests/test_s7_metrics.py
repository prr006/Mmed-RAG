"""S7 gate — metrics and statistics (G-METRICS).

Every expected value is derived by hand in the docstring or in the assertion, and
AUROC is cross-checked against an independent implementation of the same
definition (D29 amendment: scikit-learn is absent, so we compare two algorithms
instead of one library).
"""

from __future__ import annotations

import random

from m1.eval import metrics as M
from m1.eval import stats as S
from m1.eval.metrics import UndefinedMetric
from m1.eval.stats import StatsError

GATE = "G-METRICS"


# --------------------------------------------------------------------------- #
# Retrieval metrics
# --------------------------------------------------------------------------- #
def test_recall_and_reciprocal_rank() -> None:
    assert M.recall_at_k(1, 5) == 1.0
    assert M.recall_at_k(5, 5) == 1.0
    assert M.recall_at_k(6, 5) == 0.0
    assert M.recall_at_k(None, 5) == 0.0, "an absent target is a miss, not an error"
    assert M.reciprocal_rank(1) == 1.0
    assert abs(M.reciprocal_rank(3) - 1 / 3) < 1e-12
    assert M.reciprocal_rank(9, 5) == 0.0


def test_precision_and_consistency() -> None:
    assert abs(M.precision_at_k([1, 1, 0], 3) - 2 / 3) < 1e-12
    try:
        M.precision_at_k([1], 3)
    except ValueError:
        pass
    else:
        raise AssertionError("precision@k accepted fewer candidates than k")
    assert abs(M.consistency_at_k([1, 1, 0], 1) - 2 / 3) < 1e-12
    assert abs(M.knn_score([1, 0, 1, 1, 0], 5) - 0.6) < 1e-12


# --------------------------------------------------------------------------- #
# AUROC — two independent implementations must agree exactly
# --------------------------------------------------------------------------- #
def test_auroc_closed_form_cases() -> None:
    assert M.auroc([3, 2, 1], [1, 1, 0]) == 1.0
    assert M.auroc([1, 2, 3], [1, 1, 0]) == 0.0
    assert M.auroc([1, 1, 1, 1], [1, 1, 0, 0]) == 0.5, "all-ties must be exactly 0.5"
    try:
        M.auroc([1, 2], [1, 1])
    except UndefinedMetric:
        pass
    else:
        raise AssertionError("single-class AUROC returned a number instead of raising")


def test_auroc_rank_and_pairwise_agree_on_random_data_with_ties() -> None:
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(4, 40)
        # coarse grid forces ties, which is where naive implementations diverge
        scores = [rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]) for _ in range(n)]
        labels = [rng.randint(0, 1) for _ in range(n)]
        if len(set(labels)) < 2:
            continue
        a = M.auroc(scores, labels)
        b = M.auroc_pairwise(scores, labels)
        assert abs(a - b) < 1e-12, (a, b)


def test_auroc_monotone_in_separation() -> None:
    base = [0.1, 0.2, 0.3, 0.4]
    labels = [0, 0, 1, 1]
    assert M.auroc(base, labels) == 1.0
    assert M.auroc([-v for v in base], labels) == 0.0


# --------------------------------------------------------------------------- #
# Classification metrics and the trivial baselines (D08/K08)
# --------------------------------------------------------------------------- #
def test_accuracy_balanced_accuracy_and_majority_baseline() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 0, 0]
    assert M.accuracy(y_true, y_pred) == 0.5
    assert M.balanced_accuracy(y_true, y_pred) == 0.5
    # the constant classifier that always says "no glaucoma" must be printed
    assert M.majority_baseline(y_true) == 0.5
    assert M.majority_baseline([0, 0, 0, 1]) == 0.75
    assert M.prevalence([0, 0, 0, 1]) == 0.25
    try:
        M.balanced_accuracy([1, 1], [1, 1])
    except UndefinedMetric:
        pass
    else:
        raise AssertionError("balanced accuracy ignored the absent class")


def test_f1_and_macro_f1() -> None:
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 1, 0]
    # cls1: tp=1 fp=1 fn=1 -> 0.5 ; cls0: tp=1 fp=1 fn=1 -> 0.5
    assert abs(M.f1_score(y_true, y_pred) - 0.5) < 1e-12
    assert abs(M.macro_f1(y_true, y_pred) - 0.5) < 1e-12
    assert M.f1_score([1, 1], [1, 1]) == 1.0
    try:
        M.macro_f1([], [])
    except UndefinedMetric:
        pass
    else:
        raise AssertionError("macro-F1 over an empty set returned a number")


# --------------------------------------------------------------------------- #
# Intervals and multiplicity
# --------------------------------------------------------------------------- #
def test_bootstrap_is_deterministic_and_degenerate_when_constant() -> None:
    values = [1.0] * 50
    first = S.bootstrap_ci(values, S.mean, n_resamples=200, seed=1)
    second = S.bootstrap_ci(values, S.mean, n_resamples=200, seed=1)
    assert (first.low, first.high) == (second.low, second.high) == (1.0, 1.0)

    spread = [0.0, 1.0] * 25
    a = S.bootstrap_ci(spread, S.mean, n_resamples=300, seed=42)
    b = S.bootstrap_ci(spread, S.mean, n_resamples=300, seed=42)
    assert (a.low, a.high) == (b.low, b.high), "same seed must reproduce the interval"
    assert a.low <= a.point <= a.high


def test_cluster_bootstrap_resamples_folds_not_queries() -> None:
    values = [1.0] * 10 + [0.0] * 10
    clusters = [0] * 10 + [1] * 10
    interval = S.bootstrap_ci(values, S.mean, n_resamples=200, seed=3, clusters=clusters)
    # with two perfectly separated blocks, resampling folds gives only 0, 0.5 or 1
    assert interval.low in (0.0, 0.5) and interval.high in (0.5, 1.0)
    try:
        S.bootstrap_ci(values, S.mean, n_resamples=10, clusters=[0] * 20)
    except StatsError:
        pass
    else:
        raise AssertionError("single-cluster bootstrap was allowed")


def test_fold_t_interval_uses_the_right_critical_value() -> None:
    flat = S.fold_t_interval([0.1] * 5)
    assert flat.low == flat.high == 0.1 and flat.method == "t(df=4)"
    two = S.fold_t_interval([0.0, 1.0])
    # mean 0.5, se = 0.5, t(0.975, df=1) = 12.706
    assert abs(two.low - (0.5 - 12.706 * 0.5)) < 1e-9
    assert S.t_critical_95(4) == 2.776


def test_mcnemar_and_holm() -> None:
    chi2, p = S.mcnemar(10, 0)
    assert abs(chi2 - 8.1) < 1e-12, chi2
    assert p < 0.01, p
    assert S.mcnemar(5, 5)[1] == 1.0
    assert S.mcnemar(0, 0) == (0.0, 1.0)
    assert S.holm([0.01, 0.04, 0.03]) == [True, False, False]
    assert S.holm([]) == []


def test_standardized_difference_and_frontier() -> None:
    assert S.standardized_difference([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) == 0.0
    curve = {1: 1.0, 3: 2.0, 5: 2.5}
    assert M.frontier_at(curve, 2.0) == 1.5
    assert M.frontier_at(curve, 0.5) == 1.0
    assert M.frontier_at(curve, 9.0) == 2.5
    try:
        M.frontier_at({}, 1.0)
    except UndefinedMetric:
        pass
    else:
        raise AssertionError("empty frontier was interpolated")
