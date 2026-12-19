"""S8 gate — deterministic five-fold partitioning (G-SPLIT, X1).

The three things this suite exists to prove: the folds **cover** the corpus, they
**never leak** a query into its own training half, and the plan is **identical**
regardless of the order in which a caller happens to read files.
"""

from __future__ import annotations

import random

from m1 import config
from m1.eval.partition import (
    FoldPlan,
    PartitionError,
    assert_no_overlap,
    make_folds,
    overlap,
)

GATE = "G-SPLIT"

CORPUS = list(range(1, 7001))


def balanced_labels(ids=CORPUS) -> dict[int, int]:
    return {i: (1 if i % 2 else 0) for i in ids}


# --------------------------------------------------------------------------- #
# Coverage, disjointness, no leakage
# --------------------------------------------------------------------------- #
def test_fold_sizes_are_balanced_on_the_real_corpus_shape() -> None:
    plan = make_folds(CORPUS, labels=balanced_labels())
    assert len(plan.folds) == config.N_FOLDS == 5
    assert plan.sizes() == {f: 1400 for f in range(5)}
    assert all(fold.n_train == 5600 for fold in plan.folds)


def test_folds_cover_the_corpus_exactly_once() -> None:
    plan = make_folds(CORPUS, labels=balanced_labels())
    seen: list[int] = []
    for fold in plan.folds:
        seen.extend(fold.query_ids)
    assert sorted(seen) == CORPUS, "query halves must partition the corpus"
    assert len(seen) == len(set(seen)), "an item appeared in two query halves"


def test_no_fold_leaks_a_query_into_its_own_training_half() -> None:
    """This is X1's whole point: fold f is queried with images it never trained on."""
    plan = make_folds(CORPUS, labels=balanced_labels())
    for fold in plan.folds:
        assert fold.leakage() == set()
        assert not (set(fold.query_ids) & set(fold.train_ids))
        assert set(fold.query_ids) | set(fold.train_ids) == set(CORPUS)
        assert set(fold.train_ids) == set(CORPUS) - set(fold.query_ids)


def test_train_halves_of_different_folds_are_not_identical() -> None:
    plan = make_folds(CORPUS, labels=balanced_labels())
    first = set(plan.train_ids(0))
    for fold in range(1, 5):
        other = set(plan.train_ids(fold))
        assert other != first
        # consecutive folds share 4,200 items: 5,600 + 5,600 − 7,000
        assert len(first & other) == 4200


def test_assert_valid_catches_a_tampered_plan() -> None:
    plan = make_folds(list(range(20)), labels={i: i % 2 for i in range(20)}, n_folds=5)
    plan.assert_valid(list(range(20)))
    try:
        plan.assert_valid(list(range(21)))
    except PartitionError as exc:
        assert "does not match the corpus" in str(exc)
    else:
        raise AssertionError("a plan missing a corpus item was accepted")


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def test_same_input_gives_the_same_plan() -> None:
    labels = balanced_labels()
    first = make_folds(CORPUS, labels=labels)
    second = make_folds(CORPUS, labels=labels)
    assert first.assignment == second.assignment
    assert first.digest() == second.digest()


def test_input_order_cannot_change_the_plan() -> None:
    labels = balanced_labels()
    shuffled = CORPUS[:]
    random.Random(99).shuffle(shuffled)
    assert make_folds(CORPUS, labels=labels).digest() == make_folds(shuffled, labels=labels).digest()


def test_a_different_seed_gives_a_different_plan_that_is_still_valid() -> None:
    labels = balanced_labels()
    a = make_folds(CORPUS, labels=labels, seed=config.PARTITION_SEED)
    b = make_folds(CORPUS, labels=labels, seed=config.PARTITION_SEED + 1)
    assert a.digest() != b.digest()
    b.assert_valid(CORPUS)
    assert b.sizes() == a.sizes()


def test_digest_is_a_pinned_regression_anchor() -> None:
    """If this literal changes, the fold assignment changed — that is a protocol event."""
    plan = make_folds(list(range(1, 51)), labels={i: i % 2 for i in range(1, 51)}, n_folds=5)
    assert plan.digest() == PINNED_DIGEST, (
        "the partition algorithm changed; seen " + plan.digest()
    )


#: Filled from the accepted implementation. Not derived from the code at run time on
#: purpose: a self-computed value would pass no matter what the code did.
PINNED_DIGEST = "82c8d31269d1c948438e1dafc5366577dbbaaa89c811729a590ef6d8cac9620f"


# --------------------------------------------------------------------------- #
# Strategies, labels, and the refusal to guess
# --------------------------------------------------------------------------- #
def test_hash_strategy_needs_no_labels_and_differs_from_stratified() -> None:
    hashed = make_folds(CORPUS, strategy="hash")
    hashed.assert_valid(CORPUS)
    assert hashed.sizes() == {f: 1400 for f in range(5)}
    stratified = make_folds(CORPUS, labels=balanced_labels())
    assert hashed.digest() != stratified.digest()


def test_stratified_keeps_both_classes_in_every_fold() -> None:
    labels = {i: (1 if i <= 500 else 0) for i in CORPUS}   # 500 positives, 6,500 negatives
    plan = make_folds(CORPUS, labels=labels)
    for fold in plan.folds:
        positives = sum(1 for i in fold.query_ids if labels[i] == 1)
        assert 0 < positives < fold.n_query, f"fold {fold.index} has {positives} positives"
    # with a hash partition the minority class can in principle clump; stratification is
    # what buys the guarantee above, which is why it is the default (D31)
    assert plan.sizes() == {f: 1400 for f in range(5)}


def test_missing_labels_are_refused_not_silently_replaced() -> None:
    partial = balanced_labels()
    partial.pop(17)
    for kwargs in ({}, {"labels": None}, {"labels": partial}):
        try:
            make_folds(CORPUS, **kwargs)
        except PartitionError as exc:
            assert "stratified" in str(exc)
            continue
        raise AssertionError(f"stratified partitioning proceeded with {kwargs}")


def test_invalid_inputs_are_refused() -> None:
    cases = [
        ({"item_ids": [1, 1, 2, 3, 4], "labels": {1: 0, 2: 1, 3: 0, 4: 1}, "n_folds": 2}, "duplicate"),
        ({"item_ids": [1, 2, 3], "labels": {1: 0, 2: 1, 3: 0}, "n_folds": 5}, "cannot fill"),
        ({"item_ids": list(range(10)), "labels": {i: i % 2 for i in range(10)}, "n_folds": 1}, "n_folds"),
        ({"item_ids": list(range(10)), "labels": {i: i % 2 for i in range(10)}, "strategy": "kmeans"}, "unknown strategy"),
        ({"item_ids": list(range(10)), "labels": {i: 2 for i in range(10)}}, "only 0/1"),
    ]
    for kwargs, needle in cases:
        item_ids = kwargs.pop("item_ids")
        try:
            make_folds(item_ids, **kwargs)
        except PartitionError as exc:
            assert needle in str(exc), (needle, str(exc))
            continue
        raise AssertionError(f"invalid configuration accepted: {item_ids} {kwargs}")


def test_small_corpora_work() -> None:
    plan = make_folds(list(range(10)), labels={i: i % 2 for i in range(10)})
    assert plan.sizes() == {f: 2 for f in range(5)}
    tiny = make_folds(list(range(5)), labels={i: i % 2 for i in range(5)})
    assert tiny.sizes() == {f: 1 for f in range(5)}
    assert all(fold.n_train == 4 for fold in tiny.folds)


def test_accessors_are_guarded() -> None:
    plan = make_folds(list(range(20)), labels={i: i % 2 for i in range(20)})
    assert plan.fold_of(7) in range(5)
    for bad in (999, -1):
        try:
            plan.fold_of(bad)
        except PartitionError:
            pass
        else:
            raise AssertionError(f"fold_of({bad}) succeeded")
    try:
        plan.query_ids(5)
    except PartitionError as exc:
        assert "out of range" in str(exc)
        return
    raise AssertionError("fold 5 was accepted by a 5-fold plan")


# --------------------------------------------------------------------------- #
# Population-level leakage (corpus vs test), used again by S1's gate
# --------------------------------------------------------------------------- #
def test_corpus_and_test_populations_must_be_disjoint() -> None:
    corpus = list(range(1, 7001))
    test = list(range(8001, 10001))
    assert overlap(corpus, test) == set()
    assert_no_overlap(corpus, test, label="corpus/test")
    try:
        assert_no_overlap(corpus, corpus[:5], label="self-overlap")
    except PartitionError as exc:
        assert "overlap" in str(exc) and "5 ids" in str(exc)
        return
    raise AssertionError("an overlapping pair of populations was accepted")


def test_fold_plan_is_hashable_and_comparable_by_digest() -> None:
    labels = balanced_labels()
    a: FoldPlan = make_folds(CORPUS, labels=labels)
    b: FoldPlan = make_folds(CORPUS, labels=labels)
    assert a.digest() == b.digest()
    assert "stratified" in a.summary()
