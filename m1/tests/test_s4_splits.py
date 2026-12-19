"""G-RETR group C — split isolation (4 tests).

The payload is one file holding all 10,000 rows, so validation rows are necessarily
in memory. D03 is therefore enforced at selection, and these tests are what makes
that enforcement real rather than aspirational: a forbidden split must raise *and*
be distinguishable from an absent one, and no corpus or query set may contain a
validation row.
"""

from __future__ import annotations

import tempfile

from m1 import config
from m1.embedding.store import SplitAbsent, SplitForbidden
from m1.eval import retrieval as ev
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


def test_validation_view_raises() -> None:
    """C1 — the reserved split is refused and stays a ConfigError for D03 callers."""
    with tempfile.TemporaryDirectory() as tmp:
        store = fx.store(tmp, train=4, val=2, tests=3)
        try:
            store.split_view("validation")
        except config.ConfigError as exc:
            assert isinstance(exc, SplitForbidden)
            assert "forbidden" in str(exc)
            assert "2 rows" in str(exc)
        else:
            raise AssertionError("the validation split was served")

        # the guard the rest of M1 uses must agree with this one
        try:
            config.guard_split("validation")
        except config.ConfigError:
            pass
        else:
            raise AssertionError("config.guard_split no longer refuses validation")

        # forbidden and absent must not look alike: a split the records never
        # mention is missing, not forbidden (U4)
        narrow = fx.store(tempfile.mkdtemp(), train=4, val=2, tests=0)
        try:
            narrow.split_view("test")
        except SplitAbsent as exc:
            assert "missing" in str(exc) and "not forbidden" in str(exc)
        else:
            raise AssertionError("an absent split must raise SplitAbsent")
        # an unknown token is a different failure again
        try:
            store.split_view("nonsense")
        except config.ConfigError as exc:
            assert not isinstance(exc, SplitAbsent | SplitForbidden)
            assert "unknown split" in str(exc)
        else:
            raise AssertionError("an unknown split token was accepted")


def test_validation_rows_never_selected() -> None:
    """C2 — no corpus or query set can contain a validation row (U4, R18)."""
    with tempfile.TemporaryDirectory() as tmp:
        store = fx.store(tmp, train=4, val=2, tests=3)
        assert store.forbidden_present() == {config.VAL: 2}

        permitted = {"train": store.split_view("training").filenames,
                     "test": store.split_view("test").filenames}
        reserved = {e.filename for e in store.records.of_split(config.VAL)}
        assert len(reserved) == 2
        for names in permitted.values():
            assert not reserved & set(names)

        p1 = set(ev.p1_corpus(store.records))
        p2 = set(ev.p2_corpus(store.records))
        assert not (p1 | p2) & reserved
        assert len(p1) == 4 and len(p2) == 4


def test_test_rows_never_enter_p1() -> None:
    """C3 — P1 lives entirely inside the training split (U2)."""
    recs = fx.records(train=5, val=2, tests=4)
    pairs = ev.p1_pairs(recs)
    corpus = ev.p1_corpus(recs)
    test_names = {e.filename for e in recs.of_split(config.TEST)}
    assert len(pairs) == 5 and len(corpus) == 5
    assert not test_names & {pair.query for pair in pairs}
    assert not test_names & set(corpus)
    for pair in pairs:
        assert pair.query == pair.document


def test_p2_corpus_is_train_only() -> None:
    """C4 — a test image in the corpus could neighbour itself and inflate AUROC."""
    recs = fx.records(train=6, val=2, tests=3)
    corpus = ev.p2_corpus(recs)
    queries = ev.p2_queries(recs)
    assert all(recs.split_of(name) == config.TRAIN for name in corpus)
    assert all(recs.split_of(name) == config.TEST for name in queries)
    ev.assert_disjoint(corpus, queries)

    try:
        ev.assert_disjoint(corpus, [corpus[0]])
    except ev.RetrievalEvalError as exc:
        assert "both corpus and queries" in str(exc)
    else:
        raise AssertionError("corpus/query overlap was accepted")
