"""G-RETR group D — chunked exact search and ranking (6 tests).

The arithmetic is identical to ``ExactIndex`` (``math.fsum`` of element-wise
products over the product of the norms), so parity here is exact and any difference
is a bug rather than a rounding artefact. Two inherited invariants are re-asserted
because they are easy to lose: never clamp ``k``, and never let an exclusion consume
a slot.
"""

from __future__ import annotations


from m1.retrieval.corpus import CorpusSearchError, assert_parity, search
from m1.retrieval.index import ExactIndex
from m1.retrieval.ranking import rank_candidates

GATE = "G-RETR"


def _corpus() -> tuple[list[int], list[list[float]]]:
    ids = [10, 11, 12, 13, 14]
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.6, 0.8, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    return ids, vectors


def _queries() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.5, 0.5, 0.5, 0.5],
        [0.0, 0.0, 1.0, 0.0],
        [0.1, 0.2, 0.3, 0.9],
        [0.7, 0.1, 0.1, 0.1],
    ]


def test_tie_rule_score_desc_then_id_asc() -> None:
    """D1 — exact ties order by ascending document id, never by discovery order."""
    forward = search([7, 3, 9], [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0]], 2)
    backward = search([9, 3, 7], [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0]], 2)
    assert [r.item_id for r in forward.results[0]] == [3, 7]
    assert [r.item_id for r in backward.results[0]] == [3, 7]
    assert [round(r.score, 12) for r in forward.results[0]] == [1.0, 1.0]
    # the shared primitive agrees
    assert [r.item_id for r in rank_candidates([9, 7, 3], [0.5, 0.5, 0.5])] == [3, 7, 9]


def test_chunk_invariance() -> None:
    """D2 — the chunk size cannot change a single id or score."""
    ids, vectors = _corpus()
    base = search(ids, vectors, _queries(), 3, chunk_rows=512)
    for chunk in (1, 2, 3, 5, 7):
        other = search(ids, vectors, _queries(), 3, chunk_rows=chunk)
        assert_parity(base, other, context=f"chunk_rows={chunk}")
        assert other.chunk_rows == chunk
    assert base.chunk_rows == 512 and base.query_count == len(_queries())


def test_exclusions_return_exactly_k() -> None:
    """D3 — an excluded id consumes no slot: k counts returned neighbours."""
    ids, vectors = _corpus()
    query = [1.0, 0.0, 0.0, 0.0]
    outcome = search(ids, vectors, [query], 2, exclude_ids={10})
    returned = [r.item_id for r in outcome.results[0]]
    assert 10 not in returned
    assert len(returned) == 2
    assert outcome.corpus_count == 4

    # excluding everything is a refusal, not an empty result
    try:
        search(ids, vectors, [query], 1, exclude_ids=ids)
    except CorpusSearchError as exc:
        assert "excluded" in str(exc)
    else:
        raise AssertionError("an all-excluded pool returned results")


def test_parity_against_exactindex_on_fixtures() -> None:
    """D4 — the chunked path agrees with the reference implementation exactly."""
    ids, vectors = _corpus()
    index = ExactIndex(ids, vectors, metric="cosine")
    reference = index.search_many(_queries(), 3)
    outcome = search(ids, vectors, _queries(), 3)
    for got_row, ref_row in zip(outcome.results, reference):
        assert [r.item_id for r in got_row] == [r.item_id for r in ref_row]
        for got, ref in zip(got_row, ref_row):
            assert got.score == ref.score, "scores must be bit-identical, not merely close"

    # a deliberately wrong comparison must be caught, or assert_parity proves nothing
    tampered = search(ids, vectors, [_queries()[0]], 3)
    try:
        assert_parity(outcome, tampered)
    except CorpusSearchError as exc:
        assert "query counts" in str(exc) or "ids differ" in str(exc)
    else:
        raise AssertionError("assert_parity accepted mismatched outcomes")


def test_boundary_tie_is_classified_not_hidden() -> None:
    """D5 — an exact score tie across the k boundary is counted, never absorbed."""
    vectors = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    query = [[1.0, 0.0]]
    tied = search([1, 2, 3], vectors, query, 1)
    assert tied.boundary_ties == 1, "position 1 and 2 share a score, so the list is ambiguous"

    clean = search([1, 2, 3], vectors, query, 3)
    assert clean.boundary_ties == 0, "with k=N there is no boundary left to be ambiguous"


def test_empty_corpus_and_k_gt_n_edges() -> None:
    """D6 — never clamp: k beyond the pool raises, and an empty pool raises."""
    try:
        search([], [], [[1.0, 0.0]], 1)
    except CorpusSearchError as exc:
        assert "empty corpus" in str(exc)
    else:
        raise AssertionError("an empty corpus was searched")

    ids, vectors = _corpus()
    try:
        search(ids, vectors, [[1.0, 0.0, 0.0, 0.0]], 6)
    except CorpusSearchError as exc:
        assert "exceeds" in str(exc)
    else:
        raise AssertionError("k > N was silently clamped (X-C5 forbids this)")
    # the same refusal the reference index makes, so callers cannot depend on a clamp
    try:
        ExactIndex(ids, vectors).search([1.0, 0.0, 0.0, 0.0], 6)
    except Exception as exc:  # noqa: BLE001 - the existing index's own error type
        assert "exceeds" in str(exc)
    else:
        raise AssertionError("ExactIndex no longer refuses k > N")
