"""G-RETR — bundle assembly and provenance (S4.1).

A bundle is what the driver is allowed to accept, so these tests pin the three ways a
bundle could lie: a missing digest, an annotation set that does not reconcile, and a
reserved split that gets silently dropped instead of reported.
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
from pathlib import Path

from m1 import config
from m1.embedding import bundle as bmod
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


def _parts(tmp: str, *, train: int = 4, val: int = 2, tests: int = 3):
    rows = fx.unit_rows(train + val + tests, config.EMBED_DIM)
    spec, _info = fx.artifact(Path(tmp), rows)
    recs = fx.parse_records(fx.records_rows(train, val, tests))
    return spec, recs, fx.csv_rows(recs)


def _bundle(tmp: str, **kwargs) -> bmod.Bundle:
    spec, recs, csv_rows = _parts(tmp)
    return bmod.build_bundle(
        image_spec=spec,
        record_rows=fx.records_rows(4, 2, 3),
        csv_rows=csv_rows,
        records_path="/derived/records.csv",
        records_sha256="a" * 64,
        checkpoint_identifier="RN50-CC12M",
        checkpoint_sha256="b" * 64,
        checkpoint_verified=False,
        **kwargs,
    )


def test_bundle_carries_every_digest() -> None:
    """The provenance block answers "which bytes produced this?" for every input."""
    with tempfile.TemporaryDirectory() as tmp:
        bundle = _bundle(tmp)
        prov = bundle.provenance()
        assert prov["schema"] == bmod.BUNDLE_SCHEMA
        assert prov["image_emb"]["file_sha256"] == bundle.image.file_sha256
        assert prov["image_emb"]["shape"] == [9, config.EMBED_DIM]
        assert prov["records"]["file_sha256"] == "a" * 64
        assert prov["checkpoint"]["sha256"] == "b" * 64
        assert prov["split_counts"] == {config.TRAIN: 4, config.VAL: 2, config.TEST: 3}
        assert "K15" in prov["digest_policy"]
        assert bundle.text is None


def test_bundle_refuses_missing_records_digest() -> None:
    """K15 applies to the records too: no digest, no bundle."""
    with tempfile.TemporaryDirectory() as tmp:
        spec, _recs, csv_rows = _parts(tmp)
        try:
            bmod.build_bundle(
                image_spec=spec,
                record_rows=fx.records_rows(4, 2, 3),
                csv_rows=csv_rows,
                records_path="/derived/records.csv",
                records_sha256="",
                checkpoint_identifier="RN50-CC12M",
                checkpoint_sha256="b" * 64,
                checkpoint_verified=False,
            )
        except bmod.BundleError as exc:
            assert "records digest absent" in str(exc)
        else:
            raise AssertionError("a bundle was built without a records digest")


def test_bundle_refuses_alignment_mismatch() -> None:
    """A `use`/`split` disagreement aborts the bundle, not just the join."""
    with tempfile.TemporaryDirectory() as tmp:
        spec, recs, _rows = _parts(tmp)
        val_name = recs.of_split(config.VAL)[0].filename
        bad_rows = fx.csv_rows(recs, use_of={val_name: "Training"})
        try:
            bmod.build_bundle(
                image_spec=spec,
                record_rows=fx.records_rows(4, 2, 3),
                csv_rows=bad_rows,
                records_path="/derived/records.csv",
                records_sha256="a" * 64,
                checkpoint_identifier="RN50-CC12M",
                checkpoint_sha256="b" * 64,
                checkpoint_verified=False,
            )
        except Exception as exc:  # noqa: BLE001 - the alignment error type
            assert "split_mismatch" in str(exc) or val_name in str(exc)
        else:
            raise AssertionError("a mismatched annotation set produced a bundle")


def test_bundle_reports_forbidden_split_as_present() -> None:
    """U4/R18: validation rows are reported as present-and-forbidden, not dropped."""
    with tempfile.TemporaryDirectory() as tmp:
        bundle = _bundle(tmp)
        assert bundle.forbidden_present() == {config.VAL: 2}
        assert bundle.provenance()["forbidden_present"] == {config.VAL: 2}


def test_bundle_refuses_short_text_payload() -> None:
    """A partial text extraction cannot be bundled for P1."""
    with tempfile.TemporaryDirectory() as tmp:
        spec, recs, csv_rows = _parts(tmp)
        text_rows = fx.unit_rows(5, config.EMBED_DIM)
        text_spec, _ = fx.artifact(Path(tmp), text_rows, name="text_embeddings.npy", role="text")
        try:
            bmod.build_bundle(
                image_spec=spec,
                text_spec=text_spec,
                record_rows=fx.records_rows(4, 2, 3),
                csv_rows=csv_rows,
                records_path="/derived/records.csv",
                records_sha256="a" * 64,
                checkpoint_identifier="RN50-CC12M",
                checkpoint_sha256="b" * 64,
                checkpoint_verified=False,
            )
        except bmod.BundleError as exc:
            assert str(config.TEXT_COUNT) in str(exc)
        else:
            raise AssertionError("a 5-row text payload was accepted for a 7,000-row corpus")


def test_provenance_json_is_stable_and_round_trips() -> None:
    """Two renderings agree byte for byte, and the JSON parses back to the same mapping."""
    with tempfile.TemporaryDirectory() as tmp:
        bundle = _bundle(tmp)
        first = bundle.provenance_json()
        second = bundle.provenance_json()
        assert first == second
        assert json.loads(first) == bundle.provenance()
        target = bundle.write_provenance(Path(tmp) / "provenance.json")
        assert target.read_text(encoding="utf-8") == first
