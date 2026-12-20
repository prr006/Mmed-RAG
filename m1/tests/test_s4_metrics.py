"""G-RETR — metrics assembly, diagnostics separation and nDCG (S4.3).

Endpoints are the D18 four and nothing else. These tests check the arithmetic against
hand computation, prove that a top-15 ranking yields the same endpoint values as a
deeper one, and enforce that a diagnostic can never be read as an endpoint.
"""

from __future__ import annotations

from m1 import config
from m1.eval import ndcg, retrieval_metrics as rm
from m1.eval.retrieval import Pair
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


def test_recall_and_mrr_match_hand_computation() -> None:
    """R@K and MRR@10 against values computed by hand."""
    rankings = {f"q{i}": list(range(1, 13)) for i in range(1, 5)}
    # the paired report sits at rank 1 / 3 / 7 / 12 for the four queries
    pairs = [
        Pair(query="q1", document="1"),
        Pair(query="q2", document="3"),
        Pair(query="q3", document="7"),
        Pair(query="q4", document="12"),
    ]
    out = rm.p1_endpoints(rankings, pairs)
    endpoints = out["endpoints"]
    assert endpoints["recall@1"] == 0.25
    assert endpoints["recall@5"] == 0.5
    assert endpoints["recall@10"] == 0.75
    expected_mrr = (1 / 1 + 1 / 3 + 1 / 7 + 0) / 4
    assert abs(endpoints["mrr@10"] - expected_mrr) < 1e-12
    assert out["rank_distribution"]["rank1"] == 1
    assert out["rank_distribution"]["beyond10"] == 1


def test_top15_equals_deeper_ranking_for_every_endpoint() -> None:
    """Stored depth does not change a single endpoint value."""
    deeper = {f"q{i}": list(range(1, 101)) for i in range(10)}
    pairs = [Pair(query=f"q{i}", document=str(i + 1)) for i in range(10)]
    short = {name: row[:15] for name, row in deeper.items()}
    a = rm.p1_endpoints(deeper, pairs)["endpoints"]
    b = rm.p1_endpoints(short, pairs)["endpoints"]
    assert a == b, f"depth changed the endpoints: {a} vs {b}"


def test_diagnostics_separated_from_endpoints() -> None:
    """U3 is structural: a diagnostic key among the endpoints is refused."""
    good = {
        "endpoints": {k: 0.5 for k in rm.ENDPOINT_KEYS},
        "diagnostics": {"ndcg@5": 0.4, "precision@5": 0.2},
    }
    endpoints, diag = rm.split_summary(good)
    assert set(endpoints) == set(rm.ENDPOINT_KEYS)
    assert set(diag) <= set(rm.DIAGNOSTIC_KEYS)

    leaked = {
        "endpoints": {**{k: 0.5 for k in rm.ENDPOINT_KEYS}, "ndcg@5": 0.9},
        "diagnostics": {"ndcg@5": 0.9},
    }
    try:
        rm.split_summary(leaked)
    except rm.MetricsError as exc:
        assert "U3" in str(exc)
    else:
        raise AssertionError("a diagnostic was accepted among the endpoints")

    try:
        rm.split_summary({"endpoints": {"recall@1": 0.5}, "diagnostics": {}})
    except rm.MetricsError as exc:
        assert "D18" in str(exc)
    else:
        raise AssertionError("a summary missing D18 endpoints was accepted")


def test_ndcg_known_values_and_undefined_case() -> None:
    """nDCG is 1.0 at the ideal order, 0.0 when the only relevant doc is last, None when none exists."""
    assert ndcg.ndcg_at_k([5, 6, 7], {5}, 1) == 1.0
    assert abs(ndcg.ndcg_at_k([5, 6, 7], {7}, 1) - 0.0) < 1e-12
    ideal = 1.0
    two = ndcg.ndcg_at_k([1, 2], {1, 2}, 2)
    assert abs(two - ideal) < 1e-12
    # relevant at positions 2 and 4 of a 4-long list
    value = ndcg.ndcg_at_k([9, 1, 9, 2], {1, 2}, 4)
    expected = (1 / 1.5849625007211563 + 1 / 2.321928094887362) / (
        1 / 1.0 + 1 / 1.5849625007211563
    )
    assert abs(value - expected) < 1e-12
    assert ndcg.ndcg_at_k([1, 2, 3], set(), 5) is None
    assert ndcg.ndcg_undefined_reason([]) is not None


def test_fold_dispersion_identity_holds_on_real_shaped_data() -> None:
    """Pooled equals the mean of fold means, exactly, for every endpoint."""
    rankings = {f"q{i}": list(range(1, 21)) for i in range(20)}
    pairs = [Pair(query=f"q{i}", document=str(1 + (i % 20))) for i in range(20)]
    fold_of = {f"q{i}": i % 5 for i in range(20)}
    out = rm.p1_endpoints(rankings, pairs, fold_of=fold_of)
    for key, row in out["fold_dispersion"].items():
        assert row["identity_holds"] is True, key
        assert len(row["fold_means"]) == 5


def test_p2_fractions_use_corpus_labels_only() -> None:
    """Top-5 fraction comes from corpus labels; a missing label is an error, not a zero."""
    rankings = {"q1": [101, 102, 103, 104, 105, 106]}
    labels = {101: 1, 102: 1, 103: 0, 104: 1, 105: 0, 106: 1}
    scores = rm.p2_knn_scores(rankings, labels, k=config.PRIMARY_K)
    assert abs(scores["q1"] - 3 / 5) < 1e-12

    try:
        rm.p2_knn_scores(rankings, {101: 1}, k=config.PRIMARY_K)
    except rm.MetricsError as exc:
        assert "no glaucoma label" in str(exc)
    else:
        raise AssertionError("a missing neighbour label was treated as a zero")

    try:
        rm.p2_knn_scores({"q1": [101, 102]}, labels, k=config.PRIMARY_K)
    except rm.MetricsError as exc:
        assert "only 2 neighbours" in str(exc)
    else:
        raise AssertionError("a short neighbour list produced a fraction")


def test_rank_of_and_absent_paired_report_is_a_miss() -> None:
    """A paired report absent from the stored ranking scores as a miss, not an error.

    k_store=15 legitimately cuts the paired report out of the window; that query
    must stay in the denominator with all four endpoints at 0.0 and land in the
    beyond10 bucket. rank_of itself still reports absence as None.
    """
    assert rm.rank_of([4, 5, 6], 5) == 2
    assert rm.rank_of([4, 5, 6], 9) is None

    rankings = {"q1": [1, 2], "q2": [3, 4]}
    pairs = [Pair(query="q1", document="7"), Pair(query="q2", document="3")]
    out = rm.p1_endpoints(rankings, pairs)
    # q1 misses: all four endpoints 0 for that query
    assert out["n_queries"] == 2, "the missing query must stay in the denominator"
    assert out["endpoints"]["recall@1"] == 0.5
    assert out["endpoints"]["recall@5"] == 0.5
    assert out["endpoints"]["recall@10"] == 0.5
    assert abs(out["endpoints"]["mrr@10"] - 0.5) < 1e-12
    assert out["rank_distribution"]["beyond10"] == 1


def test_endpoint_values_at_ranks_1_5_10_15_and_absent() -> None:
    """The five P1 rank cases, hand-computed (D18: R@1/5/10, MRR@10)."""
    # a 15-deep stored ranking; one query per case
    base = list(range(1, 16))
    rankings = {f"q{r}": list(base) for r in (1, 5, 10, 15)}
    rankings["qabsent"] = list(base)
    pairs = [
        Pair(query="q1", document="1"),          # rank 1
        Pair(query="q5", document="5"),          # rank 5
        Pair(query="q10", document="10"),        # rank 10
        Pair(query="q15", document="15"),        # rank 15 — outside MRR@10
        Pair(query="qabsent", document="999"),   # absent from the stored top-15
    ]
    out = rm.p1_endpoints(rankings, pairs)
    e = out["endpoints"]
    assert out["n_queries"] == 5, "every query stays in the denominator"
    # rank 1 → (1,1,1,1); rank 5 → (0,1,1,1/5); rank 10 → (0,0,1,1/10);
    # rank 15 → (0,0,0,0); absent → (0,0,0,0)
    assert e == {
        "recall@1": (1 + 0 + 0 + 0 + 0) / 5,
        "recall@5": (1 + 1 + 0 + 0 + 0) / 5,
        "recall@10": (1 + 1 + 1 + 0 + 0) / 5,
        "mrr@10": (1 + 1 / 5 + 1 / 10 + 0 + 0) / 5,
    }
    dist = out["rank_distribution"]
    assert dist["rank1"] == 1
    assert dist["rank2_5"] == 1
    assert dist["rank6_10"] == 1
    assert dist["beyond10"] == 2, "rank 15 and the absent report both count as beyond10"

    # each case in isolation, to pin the exact required values
    for document, expected in (
        ("1", dict(r1=1.0, r5=1.0, r10=1.0, mrr=1.0)),
        ("5", dict(r1=0.0, r5=1.0, r10=1.0, mrr=1 / 5)),
        ("10", dict(r1=0.0, r5=0.0, r10=1.0, mrr=1 / 10)),
        ("15", dict(r1=0.0, r5=0.0, r10=0.0, mrr=0.0)),
        ("999", dict(r1=0.0, r5=0.0, r10=0.0, mrr=0.0)),
    ):
        single = rm.p1_endpoints({"q": list(range(1, 16))}, [Pair(query="q", document=document)])
        got = single["endpoints"]
        assert got["recall@1"] == expected["r1"], document
        assert got["recall@5"] == expected["r5"], document
        assert got["recall@10"] == expected["r10"], document
        assert abs(got["mrr@10"] - expected["mrr"]) < 1e-12, document


def test_duplicate_pair_is_refused() -> None:
    """One query, one pair: a second pair for the same query is a hard error."""
    rankings = {"q1": [1, 2]}
    pairs = [Pair(query="q1", document="1"), Pair(query="q1", document="2")]
    try:
        rm.p1_endpoints(rankings, pairs)
    except rm.MetricsError as exc:
        assert "more than one pair" in str(exc)
    else:
        raise AssertionError("a duplicated query pair scored without complaint")


def test_diagnostics_cover_every_configured_depth() -> None:
    """Diagnostics are emitted for each RETR_DIAG_K value, and stay out of endpoints."""
    rankings = {f"q{i}": list(range(1, 21)) for i in range(4)}
    relevance = {f"q{i}": [1, 2] for i in range(4)}
    out = rm.diagnostics(rankings, relevance)
    for k in config.RETR_DIAG_K:
        assert f"precision@{k}" in out and f"ndcg@{k}" in out
    assert not set(out) & set(rm.ENDPOINT_KEYS)
