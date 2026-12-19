"""S5-core gate — exact nearest-neighbour retrieval (G-INDEX, first half).

Synthetic embeddings only: no medical images, no dataset paths, no GPU.
Every expected score is hand-derived in the assertion or the docstring.
"""

from __future__ import annotations

import json
import math
import random
import tempfile
from pathlib import Path

from m1.retrieval.index import ExactIndex, IndexConfigError

GATE = "G-INDEX"


def unit_index(**kwargs) -> ExactIndex:
    """ids 10/20/30 with vectors e1, e2, (1,1)."""
    return ExactIndex([10, 20, 30], [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], **kwargs)


# --------------------------------------------------------------------------- #
# Correctness of the score itself
# --------------------------------------------------------------------------- #
def test_hand_computed_cosines_and_order() -> None:
    index = unit_index()
    scores = index.scores_against([1.0, 0.0])
    assert scores[0] == 1.0
    assert scores[1] == 0.0
    assert abs(scores[2] - 1 / math.sqrt(2)) < 1e-15
    assert [row.item_id for row in index.search([1.0, 0.0], 3)] == [10, 30, 20]


def test_negative_cosines_rank_below_positive_ones() -> None:
    index = ExactIndex([1, 2], [[1.0, 0.0], [-1.0, 0.0]])
    rows = index.search([1.0, 0.0], 2)
    assert [r.item_id for r in rows] == [1, 2]
    assert rows[0].score == 1.0 and rows[1].score == -1.0


def test_cosine_scores_stay_in_range() -> None:
    rng = random.Random(11)
    vectors = [[rng.uniform(-3, 3) for _ in range(7)] for _ in range(40)]
    index = ExactIndex(list(range(40)), vectors)
    for _ in range(10):
        query = [rng.uniform(-3, 3) for _ in range(7)]
        for score in index.scores_against(query):
            assert -1.0 - 1e-9 <= score <= 1.0 + 1e-9, score


def test_ip_equals_cosine_on_unit_vectors() -> None:
    vectors = [[1.0, 0.0], [0.0, 1.0], [1 / math.sqrt(2), 1 / math.sqrt(2)]]
    ids = [1, 2, 3]
    cosine = ExactIndex(ids, vectors, metric="cosine")
    ip = ExactIndex(ids, vectors, metric="ip")
    for query in ([1.0, 0.0], [0.6, 0.8], [0.0, 1.0]):
        left, right = cosine.scores_against(query), ip.scores_against(query)
        for a, b in zip(left, right):
            assert abs(a - b) < 1e-12


def test_ip_metric_refuses_non_unit_vectors() -> None:
    try:
        ExactIndex([1], [[1.0, 1.0]], metric="ip")
    except IndexConfigError as exc:
        assert "unit" in str(exc).lower()
        return
    raise AssertionError("inner-product index accepted a non-unit vector")


def test_logit_scale_cannot_change_a_ranking() -> None:
    """S = logit_scale · cos with logit_scale > 0 is a monotone rescaling."""
    rng = random.Random(3)
    vectors = [[rng.uniform(-1, 1) for _ in range(5)] for _ in range(30)]
    index = ExactIndex(list(range(30)), vectors)
    query = [rng.uniform(-1, 1) for _ in range(5)]
    scores = index.scores_against(query)
    ranked = index.search(query, 10)
    for scale in (14.28, 100.0):
        rescaled = sorted(range(30), key=lambda i: (-scale * scores[i], i))[:10]
        assert rescaled == [r.item_id for r in ranked]


# --------------------------------------------------------------------------- #
# Determinism, ties, exclusion
# --------------------------------------------------------------------------- #
def test_scores_are_bitwise_independent_of_index_order() -> None:
    """math.fsum is correctly rounded, so permutation cannot change a bit (K03)."""
    rng = random.Random(5)
    ids = list(range(120))
    vectors = [[rng.uniform(-1, 1) for _ in range(9)] for _ in ids]
    straight = ExactIndex(ids, vectors)

    shuffled_ids = ids[:]
    rng.shuffle(shuffled_ids)
    permuted = ExactIndex(shuffled_ids, [vectors[i] for i in shuffled_ids])

    for _ in range(5):
        query = [rng.uniform(-1, 1) for _ in range(9)]
        left = dict(zip(straight.ids, straight.scores_against(query)))
        right = dict(zip(permuted.ids, permuted.scores_against(query)))
        for item_id in ids:
            assert left[item_id] == right[item_id], f"id {item_id} moved by {left[item_id] - right[item_id]!r}"


def test_identical_scores_are_ordered_by_ascending_id() -> None:
    index = ExactIndex([5, 2, 9], [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    rows = index.search([1.0, 0.0], 3)
    assert [r.item_id for r in rows] == [2, 5, 9]
    assert [r.rank for r in rows] == [1, 2, 3]
    assert all(r.score == 1.0 for r in rows)


def test_exclude_ids_removes_without_renumbering_scores() -> None:
    index = unit_index()
    rows = index.search([1.0, 0.0], 2, exclude_ids=[10])
    assert [r.item_id for r in rows] == [30, 20]
    assert abs(rows[0].score - 1 / math.sqrt(2)) < 1e-15
    try:
        index.search([1.0, 0.0], 3, exclude_ids=[10])
    except IndexConfigError as exc:
        assert "exceeds" in str(exc)
        return
    raise AssertionError("k larger than the searchable set was not refused")


def test_search_many_matches_per_query_search() -> None:
    rng = random.Random(9)
    vectors = [[rng.uniform(-1, 1) for _ in range(4)] for _ in range(25)]
    index = ExactIndex(list(range(25)), vectors)
    queries = [[rng.uniform(-1, 1) for _ in range(4)] for _ in range(6)]
    batch = index.search_many(queries, 5)
    for query, rows in zip(queries, batch):
        single = index.search(query, 5)
        assert [r.item_id for r in rows] == [r.item_id for r in single]
        assert [r.score for r in rows] == [r.score for r in single]


def test_brute_force_oracle_agrees() -> None:
    """Independent O(n) loop, no fsum, no shared ranking code."""
    rng = random.Random(21)
    n, dim = 200, 8
    vectors = [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(n)]
    index = ExactIndex(list(range(n)), vectors)

    for _ in range(20):
        query = [rng.uniform(-1, 1) for _ in range(dim)]
        naive = []
        for item_id, vector in enumerate(vectors):
            dot = sum(a * b for a, b in zip(query, vector))
            norm = math.sqrt(sum(a * a for a in query)) * math.sqrt(sum(b * b for b in vector))
            naive.append((-dot / norm, item_id))
        naive.sort()
        expected = [item_id for _, item_id in naive[:5]]
        assert [r.item_id for r in index.search(query, 5)] == expected


# --------------------------------------------------------------------------- #
# Invalid input and edge cases — every one must raise, never absorb
# --------------------------------------------------------------------------- #
def test_dimension_and_length_mismatches_are_refused() -> None:
    try:
        ExactIndex([1, 2], [[1.0, 0.0]])
    except IndexConfigError as exc:
        assert "vectors" in str(exc)
    else:
        raise AssertionError("id/vector count mismatch accepted")

    try:
        ExactIndex([1], [[1.0, 0.0], [0.0, 1.0]])
    except IndexConfigError:
        pass
    else:
        raise AssertionError("ragged vectors accepted")

    index = unit_index()
    try:
        index.scores_against([1.0, 0.0, 0.0])
    except IndexConfigError as exc:
        assert "dim" in str(exc)
        return
    raise AssertionError("query of the wrong dimension accepted")


def test_zero_vectors_are_refused_on_both_sides() -> None:
    try:
        ExactIndex([1], [[0.0, 0.0]])
    except IndexConfigError as exc:
        assert "zero" in str(exc).lower()
    else:
        raise AssertionError("zero vector admitted into the index")
    try:
        unit_index().scores_against([0.0, 0.0])
    except IndexConfigError as exc:
        assert "zero" in str(exc).lower()
        return
    raise AssertionError("zero-length query accepted")


def test_non_finite_values_are_refused() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        try:
            ExactIndex([1], [[bad, 0.0]])
        except IndexConfigError:
            pass
        else:
            raise AssertionError(f"index accepted {bad!r}")
        try:
            unit_index().scores_against([bad, 0.0])
        except IndexConfigError:
            continue
        raise AssertionError(f"query accepted {bad!r}")


def test_duplicate_ids_and_unknown_metric_are_refused() -> None:
    try:
        ExactIndex([1, 1], [[1.0, 0.0], [0.0, 1.0]])
    except IndexConfigError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate ids accepted")
    try:
        ExactIndex([1], [[1.0, 0.0]], metric="l2")
    except IndexConfigError as exc:
        assert "metric" in str(exc)
        return
    raise AssertionError("unknown metric accepted")


def test_k_bounds_and_empty_index() -> None:
    index = unit_index()
    assert len(index) == 3 and index.dim == 2 and index.metric == "cosine"
    assert len(index.search([1.0, 0.0], 3)) == 3
    for bad_k in (0, -1, 4):
        try:
            index.search([1.0, 0.0], bad_k)
        except IndexConfigError:
            continue
        raise AssertionError(f"k={bad_k} accepted")

    empty = ExactIndex([], [])
    assert len(empty) == 0
    try:
        empty.search([1.0, 0.0], 1)
    except IndexConfigError as exc:
        assert "empty" in str(exc)
        return
    raise AssertionError("search on an empty index did not raise")


def test_single_item_index() -> None:
    index = ExactIndex([42], [[2.0, 0.0]])
    rows = index.search([2.0, 0.0], 1)
    assert len(rows) == 1 and rows[0].item_id == 42 and rows[0].score == 1.0


# --------------------------------------------------------------------------- #
# Persistence — bit-exact reload, and a checksum that actually bites
# --------------------------------------------------------------------------- #
def _toy_index() -> ExactIndex:
    rng = random.Random(17)
    vectors = [[rng.uniform(-1, 1) for _ in range(6)] for _ in range(15)]
    return ExactIndex(list(range(100, 115)), vectors)


def test_save_load_is_bit_identical() -> None:
    index = _toy_index()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "index.bin"
        digest = index.save(path)
        assert len(digest) == 64
        loaded = ExactIndex.load(path)
    assert loaded.ids == index.ids
    assert loaded.dim == index.dim and loaded.metric == index.metric == "cosine"
    assert len(loaded) == len(index)
    rng = random.Random(19)
    for _ in range(5):
        query = [rng.uniform(-1, 1) for _ in range(6)]
        assert loaded.scores_against(query) == index.scores_against(query)


def test_corrupt_payload_is_refused() -> None:
    index = _toy_index()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "index.bin"
        index.save(path)
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 0xFF
        path.write_bytes(bytes(raw))
        try:
            ExactIndex.load(path)
        except IndexConfigError as exc:
            assert "checksum" in str(exc)
            return
    raise AssertionError("a corrupted payload loaded without complaint")


def test_tampered_header_is_refused() -> None:
    index = _toy_index()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "index.bin"
        index.save(path)
        head, _, payload = path.read_bytes().partition(b"\n")
        header = json.loads(head)
        header["ids"][0] = 999          # checksum covers the ids as well as the payload
        path.write_bytes(json.dumps(header).encode() + b"\n" + payload)
        try:
            ExactIndex.load(path)
        except IndexConfigError as exc:
            assert "checksum" in str(exc)
            return
    raise AssertionError("a tampered id table loaded without complaint")
