"""G-RETR group G — the approved P2 construction (5 tests).

P2 is the confirmatory endpoint: 7,000 training images as corpus, 2,000 official
test images as queries, rankings frozen before any label is read, the top-5
glaucoma fraction taken from *training neighbours'* labels, and AUROC computed after
joining frozen predictions to test labels by filename. The deferred 713 endpoint
must refuse to run rather than be approximated.
"""

from __future__ import annotations

import dataclasses
import inspect as pyinspect

from m1 import config
from m1.eval import retrieval as ev
from m1.eval.metrics import auroc
from m1.experiment.retrieval_run import validate_retrieval_record
from m1.retrieval.corpus import search
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


def test_p2_queries_are_the_2000_test_images() -> None:
    """G1 — the confirmatory query set is exactly the 2,000 official test images."""
    recs = fx.parse_records(fx.records_rows(7_000, 1_000, 2_000))
    queries = ev.p2_queries(recs)
    corpus = ev.p2_corpus(recs)
    assert len(queries) == config.EXPECTED_COUNTS["test_images_full"] == 2_000
    assert len(corpus) == config.EXPECTED_COUNTS["train_images"] == 7_000
    assert set(queries) == {e.filename for e in recs.of_split(config.TEST)}
    ev.assert_disjoint(corpus, queries)


def test_p2_labels_unavailable_until_ranking_frozen() -> None:
    """G2 — ranking cannot see labels, and label access before the freeze fails."""
    freeze = ev.RankingFreeze(stage="P2")
    labels = {"a.npz": 1, "b.npz": 0}

    try:
        freeze.labels_for(labels, "a.npz")
    except ev.LabelsLocked as exc:
        assert "before the ranking was frozen" in str(exc)
    else:
        raise AssertionError("labels were readable before the ranking freeze")

    freeze.mark_ranked([[1, 2, 3]])
    assert freeze.labels_for(labels, "a.npz") == 1

    # structurally, too: the search path has no parameter a label could enter through
    params = set(pyinspect.signature(search).parameters)
    assert not {p for p in params if "label" in p}, params
    assert freeze.frozen_rankings == ((1, 2, 3),)


def test_p2_glaucoma_fraction_and_auroc_alignment() -> None:
    """G3 — fraction from training neighbours; AUROC joined by filename, not position."""
    neighbours = [101, 102, 103, 104, 105]
    corpus_labels = {101: 1, 102: 1, 103: 0, 104: 1, 105: 0}
    fraction = ev.glaucoma_fraction(neighbours, corpus_labels, k=config.PRIMARY_K)
    assert abs(fraction - 3 / 5) < 1e-12
    assert abs(ev.glaucoma_fraction(neighbours, corpus_labels, k=3) - 2 / 3) < 1e-12

    # never pad a short neighbour list into a fake fraction
    try:
        ev.glaucoma_fraction(neighbours[:4], corpus_labels, k=5)
    except ev.RetrievalEvalError as exc:
        assert "never pad" in str(exc)
    else:
        raise AssertionError("a short neighbour list produced a fraction")

    predictions = {"data_00001.npz": 0.9, "data_00002.npz": 0.1,
                   "data_00003.npz": 0.4, "data_00004.npz": 0.8}
    labels = {"data_00004.npz": 1, "data_00003.npz": 0,
              "data_00002.npz": 1, "data_00001.npz": 0}  # deliberately another order
    joined = ev.auroc_from_frozen(predictions, labels)

    names = sorted(predictions)
    by_name = auroc([predictions[n] for n in names], [labels[n] for n in names])
    assert abs(joined - by_name) < 1e-12

    positional = auroc(list(predictions.values()), list(labels.values()))
    assert abs(positional - joined) > 1e-6, (
        "the fixture must distinguish a positional join from a filename join"
    )

    try:
        ev.auroc_from_frozen(predictions, {**labels, "data_00009.npz": 1})
    except ev.RetrievalEvalError as exc:
        assert "mismatch" in str(exc)
    else:
        raise AssertionError("a key mismatch was silently tolerated")


def test_self_exclusion_in_corpus_diagnostic() -> None:
    """G4 — an in-corpus diagnostic never lets a query neighbour itself."""
    ids = [1, 2, 3, 4]
    vectors = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.6, 0.4]]
    outcome = search(ids, vectors, [[1.0, 0.0]], 2, exclude_ids={1})
    returned = [row.item_id for row in outcome.results[0]]
    assert 1 not in returned
    assert len(returned) == 2
    assert outcome.corpus_count == 3


def test_subset_713_endpoint_refused_without_provenance() -> None:
    """G5 — the deferred endpoint refuses; no substitute subset is constructed."""
    for provenance in (None, "", "an undocumented recollection"):
        try:
            ev.request_subset_713(provenance=provenance)
        except ev.EndpointDeferred as exc:
            assert config.SUBSET_713 in str(exc)
            assert "No replacement subset" in str(exc)
        else:
            raise AssertionError(f"the 713 endpoint ran with provenance={provenance!r}")

    # and the run record refuses to claim it ran
    claimed = dataclasses.replace(fx.p2_record(), subset=config.SUBSET_713)
    violations = validate_retrieval_record(claimed)
    assert any("deferred" in v for v in violations), violations
