"""G-RETR group A — artefact integrity and loader (8 tests).

Every test here exists to catch a specific silent failure: a reshaped payload, a
mixed precision, a digest that no longer matches, a truncated copy, a NaN, an
un-normalised export, or a partial text extraction. All of them must raise, because
each one would otherwise produce a plausible-looking number from nonsense.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

from m1 import config
from m1.data.schema import M1Error
from m1.embedding.artifacts import (
    check_finite_and_unit_norm,
    inspect,
    inspect_all,
)
from m1.experiment.retrieval_run import validate_retrieval_record
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


def _raises(fn) -> Exception:
    try:
        fn()
    except M1Error as exc:  # noqa: PERF203 - the point is the error
        return exc
    raise AssertionError("expected an M1Error, got a silent success")


def test_declared_shape_matches_npy_header() -> None:
    """A1 — a declared shape that disagrees with the header is refused, not reshaped."""
    rows = fx.unit_rows(5, 4)
    with tempfile.TemporaryDirectory() as tmp:
        path = fx.write_npy(Path(tmp) / "e.npy", rows)
        good = fx.spec_for(path, rows)
        assert inspect(good).shape == (5, 4)

        wrong = dataclasses.replace(good, expected_shape=(4, 5))
        exc = _raises(lambda: inspect(wrong))
        assert "shape" in str(exc) and "refused" in str(exc)
        assert not isinstance(exc, AssertionError)


def test_dtype_must_be_float32() -> None:
    """A2 — float64 (and any other precision) is refused: K16 allows one precision."""
    rows = [[0.6, 0.8], [0.8, 0.6]]
    with tempfile.TemporaryDirectory() as tmp:
        path = fx.write_npy(Path(tmp) / "f64.npy", rows, dtype="<f8")
        spec = dataclasses.replace(fx.spec_for(path, rows), expected_shape=(2, 2))
        exc = _raises(lambda: inspect(spec))
        assert "float32" in str(exc) and "K16" in str(exc)


def test_digest_mismatch_aborts() -> None:
    """A3 — a recomputed digest that differs from the declaration stops the run."""
    rows = fx.unit_rows(3, 4)
    with tempfile.TemporaryDirectory() as tmp:
        path = fx.write_npy(Path(tmp) / "e.npy", rows)
        spec = dataclasses.replace(fx.spec_for(path, rows), file_sha256="0" * 64)
        exc = _raises(lambda: inspect(spec))
        assert "digest mismatch" in str(exc) and "K15" in str(exc)


def test_missing_digest_aborts() -> None:
    """A4 — an absent digest is a refusal, because there is no override flag."""
    rows = fx.unit_rows(3, 4)
    with tempfile.TemporaryDirectory() as tmp:
        path = fx.write_npy(Path(tmp) / "e.npy", rows)
        spec = dataclasses.replace(fx.spec_for(path, rows), file_sha256=None)
        exc = _raises(lambda: inspect(spec))
        assert "no digest declared" in str(exc) and "override" in str(exc)


def test_byte_count_matches_header() -> None:
    """A5 — a truncated payload that still parses a valid header is refused."""
    rows = fx.unit_rows(4, 4)
    with tempfile.TemporaryDirectory() as tmp:
        path = fx.write_npy(Path(tmp) / "e.npy", rows)
        good = fx.spec_for(path, rows)
        raw = path.read_bytes()
        path.write_bytes(raw[:-4])
        spec = dataclasses.replace(good, file_sha256=fx.sha(path))
        exc = _raises(lambda: inspect(spec))
        assert "bytes" in str(exc) and "truncated" in str(exc)


def test_non_finite_payload_rejected() -> None:
    """A6 — NaN or Inf is refused; NaN scores make every comparison False silently."""
    rows = [[0.6, 0.8], [float("nan"), 1.0]]
    with tempfile.TemporaryDirectory() as tmp:
        path = fx.write_npy(Path(tmp) / "e.npy", rows)
        spec = dataclasses.replace(fx.spec_for(path, rows), expected_shape=(2, 2))
        info = inspect(spec)
        exc = _raises(lambda: check_finite_and_unit_norm(info))
        assert "NaN" in str(exc)


def test_row_norms_within_embed_tol() -> None:
    """A7 — an un-normalised export is caught; cosine would silently become a dot product."""
    rows = [[1.2, 1.6], [0.6, 0.8]]
    with tempfile.TemporaryDirectory() as tmp:
        path = fx.write_npy(Path(tmp) / "e.npy", rows)
        spec = dataclasses.replace(fx.spec_for(path, rows), expected_shape=(2, 2))
        info = inspect(spec)
        exc = _raises(lambda: check_finite_and_unit_norm(info))
        assert "EMBED_TOL" in str(exc)

        unit = inspect(dataclasses.replace(fx.spec_for(fx.write_npy(Path(tmp) / "u.npy", [[0.6, 0.8]]), [[0.6, 0.8]]), expected_shape=(1, 2)))
        check = check_finite_and_unit_norm(unit)
        assert check.max_norm_dev <= config.EMBED_TOL


def test_text_payload_count_matches_text_count() -> None:
    """A8 — a partial text extraction cannot satisfy the declared corpus shape."""
    rows = fx.unit_rows(5, 4)
    with tempfile.TemporaryDirectory() as tmp:
        path = fx.write_npy(Path(tmp) / "text_embeddings.npy", rows)
        spec = dataclasses.replace(
            fx.spec_for(path, rows, role="text"),
            expected_shape=(config.TEXT_COUNT, config.EMBED_DIM),
        )
        exc = _raises(lambda: inspect(spec))
        assert str(config.TEXT_COUNT) in str(exc)

        # K16 across artefacts: two payloads must share one dimension.
        with tempfile.TemporaryDirectory() as other:
            wide = fx.unit_rows(2, 6)
            wide_path = fx.write_npy(Path(other) / "w.npy", wide)
            exc2 = _raises(
                lambda: inspect_all([fx.spec_for(path, rows), fx.spec_for(wide_path, wide)])
            )
            assert "K16" in str(exc2)

        # and a record whose text payload is short of TEXT_COUNT is refused
        short = dataclasses.replace(fx.p1_record().text_emb, count=6912)
        violations = validate_retrieval_record(dataclasses.replace(fx.p1_record(), text_emb=short))
        assert any("TEXT_COUNT" in v or "shape" in v for v in violations)
