"""G-RETR group F — the approved P1 construction (4 tests).

P1 is a frozen image-text alignment evaluation: 7,000 training images query a
7,000-document corpus of the same split's summaries, and each query's paired report
is present. These four tests exist because rev 2 got exactly this wrong, and because
the claim attached to the number is as much part of the protocol as the number.
"""

from __future__ import annotations

from m1.eval import retrieval as ev
from m1.experiment.retrieval_run import CLAIM_SCOPES, validate_retrieval_record, warnings_for_record
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


def _p1_fixture() -> tuple[ev.Pair, ...]:
    recs = fx.records(train=5, val=2, tests=3)
    pairs = ev.p1_pairs(recs)
    corpus = ev.p1_corpus(recs)
    ev.assert_paired_in_corpus(pairs, corpus)
    return pairs


def test_paired_report_is_in_the_corpus() -> None:
    """F1 — Option A's defining property: the paired report is rankable."""
    recs = fx.records(train=5, val=2, tests=3)
    pairs = ev.p1_pairs(recs)
    corpus = list(ev.p1_corpus(recs))
    assert len(pairs) == 5 and len(corpus) == 5
    for pair in pairs:
        assert pair.document in corpus, "the paired report must be a candidate, not a held-out target"

    # the rev-2 shape (corpus minus the paired report) must be rejected outright
    crippled = corpus[1:]
    try:
        ev.assert_paired_in_corpus(pairs, crippled)
    except ev.RetrievalEvalError as exc:
        assert "rev-2" in str(exc) or "capped at 0" in str(exc)
    else:
        raise AssertionError("a corpus missing a paired report was accepted")


def test_fold_mean_equals_pooled_mean() -> None:
    """F2 — fold reporting is dispersion only: it cannot move the primary number."""
    values = {f"q{i}": float(i % 5) for i in range(20)}
    fold_of = {name: i % 5 for i, name in enumerate(sorted(values))}
    pooled = ev.pooled_and_fold_means(values, fold_of)
    assert pooled.n == 20 and len(pooled.fold_means) == 5
    mean_of_means = sum(pooled.fold_means.values()) / len(pooled.fold_means)
    assert abs(mean_of_means - pooled.pooled) < 1e-12

    # a mismatch between the two key sets is refused rather than silently intersected
    broken = dict(values)
    broken.pop("q0")
    try:
        ev.pooled_and_fold_means(broken, fold_of)
    except ev.RetrievalEvalError as exc:
        assert "disagree" in str(exc)
    else:
        raise AssertionError("mismatched query sets were aggregated silently")


def test_duplicate_collisions_counted_primary_unchanged() -> None:
    """F3 — collisions are reported, and the primary relevance stays paired-only (U1)."""
    recs = fx.records(train=3, val=1, tests=1)
    pairs = ev.p1_pairs(recs)
    names = list(ev.p1_corpus(recs))

    distinct = {name: f"report {i}" for i, name in enumerate(names)}
    collision_free = ev.duplicate_collisions(pairs, names, text_of=distinct)
    assert collision_free.n_colliding_queries == 0

    # give the last document the same text as the first pair's document
    duplicated = dict(distinct)
    duplicated[names[2]] = distinct[names[0]]
    report = ev.duplicate_collisions(pairs, names, text_of=duplicated)
    assert report.n_colliding_queries >= 1
    assert report.multiplicity_histogram.get(1, 0) >= 1
    assert report.as_dict()["n_queries"] == len(pairs)

    # the primary relevance is still a singleton, whatever the count says
    for pair in pairs:
        relevance = {p.document for p in pairs if p.query == pair.query}
        assert relevance == {pair.document}


def test_claim_scope_is_permitted_enum_value() -> None:
    """F4 — the closed allowlist decides, not a forbidden-word scan."""
    assert CLAIM_SCOPES == ("frozen_alignment", "knn_confirmatory")

    assert validate_retrieval_record(fx.p1_record()) == []

    bad = validate_retrieval_record(fx.p1_record(claim_scope="generalization"))
    assert any("allowlist" in v for v in bad), bad

    # a P1 record may not borrow the P2 scope either
    wrong_track = validate_retrieval_record(fx.p1_record(claim_scope="knn_confirmatory"))
    assert any("frozen_alignment" in v for v in wrong_track)

    # a suspicious *word* alone must not fail validation: the enum is authoritative,
    # the scan is a warning. If this ever flips, the scan has become the gate.
    wordy = fx.p1_record(design="cross-validation")
    assert validate_retrieval_record(wordy) == []
    assert any("cross-validation" in w for w in warnings_for_record(wordy))
