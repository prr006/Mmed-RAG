"""G-RETR group B — filename alignment and join (8 tests).

The join is the single most dangerous step in S4: a positional zip of the annotation
CSV against the embedding records produces a perfectly plausible result with every
label attached to the wrong image. These tests pin the contract that makes that
impossible — join by name, refuse duplicates, refuse missing and extra rows, refuse
a `use`/`split` disagreement, and keep id arithmetic out of the API entirely.
"""

from __future__ import annotations

import inspect as pyinspect

from m1.embedding import alignment as al
from m1.embedding import store as emb_store
from m1.retrieval import corpus as corpus_mod
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"

_BANNED_PARAMS = {"id", "ids_start", "start", "end", "lo", "hi", "row_start", "row_end",
                  "first_row", "last_row", "min_id", "max_id", "from_row", "to_row"}


def _kind(fn) -> str:
    try:
        fn()
    except al.AlignmentError as exc:
        return exc.kind
    raise AssertionError("expected AlignmentError, got a silent success")


def test_join_is_by_filename_not_row_order() -> None:
    """B1 — shuffling the CSV changes nothing: position comes from the records only."""
    recs = fx.records(train=4, val=2, tests=3)
    rows = fx.csv_rows(recs)
    forward = al.build_alignment(rows, recs)
    backward = al.build_alignment(list(reversed(rows)), recs)

    for name in recs.filenames():
        assert forward.row_of(name) == recs.row_of(name) == backward.row_of(name)
        assert forward.split_of(name) == backward.split_of(name)
    assert forward.csv_order != backward.csv_order  # order really did change


def test_duplicate_filename_in_records_aborts() -> None:
    """B2 — two records for one image would let one silently shadow the other."""
    rows = fx.records_rows(2, 1, 1)
    rows.append({"filename": rows[0]["filename"], "split": "test"})
    assert _kind(lambda: al.parse_records(rows)) == "duplicate_records"


def test_duplicate_filename_in_csv_aborts() -> None:
    """B3 — a duplicated CSV row would inflate the query set without a trace."""
    recs = fx.records(train=2, val=1, tests=1)
    rows = fx.csv_rows(recs)
    rows.append(dict(rows[-1]))
    assert _kind(lambda: al.build_alignment(rows, recs)) == "duplicate_csv"


def test_missing_record_aborts() -> None:
    """B4 — a CSV filename with no embedding row would vanish from every denominator."""
    recs = fx.records(train=2, val=1, tests=1)
    rows = fx.csv_rows(recs)
    rows[0] = {"filename": "data_99999.npz", "use": "Training"}
    assert _kind(lambda: al.build_alignment(rows, recs)) == "missing_record"


def test_extra_record_aborts() -> None:
    """B5 — a record with no CSV row has an unknown split and unknown text."""
    recs = fx.records(train=2, val=1, tests=1)
    rows = fx.csv_rows(recs)[:-1]
    assert _kind(lambda: al.build_alignment(rows, recs)) == "extra_record"


def test_use_and_record_split_must_agree() -> None:
    """B6 — neither source wins silently when `use` and `split` disagree."""
    recs = fx.records(train=2, val=1, tests=1)
    val_name = recs.of_split("validation")[0].filename
    rows = fx.csv_rows(recs, use_of={val_name: "Training"})
    try:
        al.build_alignment(rows, recs)
    except al.AlignmentError as exc:
        assert exc.kind == "split_mismatch"
        assert val_name in str(exc)
        return
    raise AssertionError("split disagreement was accepted")


def test_unknown_use_token_aborts() -> None:
    """B7 — an unrecognised `use` value never defaults to train."""
    recs = fx.records(train=2, val=1, tests=1)
    rows = fx.csv_rows(recs, use_of={recs.filenames()[0]: "Valid"})
    try:
        al.build_alignment(rows, recs)
    except al.AlignmentError as exc:
        assert exc.kind == "unknown_use"
        assert "Valid" in str(exc)
        return
    raise AssertionError("an unknown use token was accepted")


def test_no_id_parameter_in_public_api() -> None:
    """B8 — no loader, store or corpus function exposes an id range to infer splits from."""
    offenders: list[str] = []
    for module in (al, emb_store, corpus_mod):
        for name, fn in vars(module).items():
            if name.startswith("_") or not callable(fn):
                continue
            if pyinspect.isclass(fn):
                members = [fn] + [getattr(fn, attr) for attr in dir(fn) if not attr.startswith("_")]
            else:
                members = [fn]
            for member in members:
                try:
                    signature = pyinspect.signature(member)
                except (TypeError, ValueError):
                    continue
                for param in signature.parameters:
                    if param in _BANNED_PARAMS or "start" in param or "end" in param:
                        offenders.append(f"{module.__name__}.{name}({param})")
    assert not offenders, f"range-style parameters found: {sorted(set(offenders))}"

    # the positive control: filename-keyed lookups are what exists instead
    recs = fx.records(train=2, val=1, tests=1)
    assert recs.row_of(recs.filenames()[2]) == 2
