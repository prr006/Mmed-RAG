"""WP7 — dataset identity in bundles, run records, and provenance.

GATE: G-DATASET. Stdlib harness (no pytest). Identity is additive: new
bundles/provenance blocks and run records carry ``dataset_id``; everything
written before WP7 still parses (``from_dict`` defaults the missing key to
the FairVLMed identity those records were made under) and every other
strictness of the record schema is unchanged. ``config_digest()`` does not
cover identity and is untouched.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

from m1 import config
from m1.dataset.fairvlmed import FAIRVLMED
from m1.embedding import bundle as bmod
from m1.experiment.retrieval_run import (
    RetrievalLedger,
    RetrievalRecordError,
    RetrievalRunRecord,
    validate_retrieval_record,
)
from m1.experiment.s4_driver import config_digest, make_record
from m1.tests import s4_fixtures as fx

GATE = "G-DATASET"


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _bundle(tmp: str, **kwargs) -> bmod.Bundle:
    rows = fx.unit_rows(9, config.EMBED_DIM)
    spec, _info = fx.artifact(Path(tmp), rows)
    return bmod.build_bundle(
        image_spec=spec,
        record_rows=fx.records_rows(4, 2, 3),
        csv_rows=fx.csv_rows(fx.parse_records(fx.records_rows(4, 2, 3))),
        records_path="/derived/records.csv",
        records_sha256="a" * 64,
        checkpoint_identifier="RN50-CC12M",
        checkpoint_sha256="b" * 64,
        checkpoint_verified=False,
        **kwargs,
    )


def test_bundle_provenance_carries_dataset_identity() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bundle = _bundle(tmp)
        assert bundle.dataset_id == "fairvlmed"
        assert bundle.provenance()["dataset_id"] == "fairvlmed"
        assert bundle.provenance()["dataset_id"] == FAIRVLMED.dataset_id

        synthetic = _bundle(tmp, dataset_id="synthetic-x")
        assert synthetic.dataset_id == "synthetic-x"
        assert synthetic.provenance()["dataset_id"] == "synthetic-x"
        # The rest of the provenance block is unchanged in shape.
        assert set(synthetic.provenance()) == set(bundle.provenance())


def test_run_record_identity_defaults_and_validates() -> None:
    record = fx.p1_record()
    assert record.dataset_id == "fairvlmed"
    assert validate_retrieval_record(record) == []

    payload = record.to_dict()
    assert payload["dataset_id"] == "fairvlmed"
    assert RetrievalRunRecord.from_dict(payload).to_dict() == payload

    # Blank identity is a schema violation, and the ledger refuses it.
    blank = dataclasses.replace(record, dataset_id="  ")
    assert any("dataset_id" in v for v in validate_retrieval_record(blank))
    _raises(
        RetrievalRecordError,
        lambda: RetrievalLedger().append(blank),
        match="dataset_id",
    )

    synthetic = dataclasses.replace(record, dataset_id="synthetic-x")
    assert validate_retrieval_record(synthetic) == []
    synthetic_payload = synthetic.to_dict()
    assert RetrievalRunRecord.from_dict(synthetic_payload).dataset_id == "synthetic-x"


def test_legacy_record_payloads_still_parse() -> None:
    """Pre-WP7 payloads (no dataset_id key) default instead of refusing."""
    payload = fx.p1_record().to_dict()
    legacy = {k: v for k, v in payload.items() if k != "dataset_id"}
    restored = RetrievalRunRecord.from_dict(legacy)
    assert restored.dataset_id == "fairvlmed"
    assert validate_retrieval_record(restored) == []

    # Every other field keeps the strict missing-field refusal.
    incomplete = {k: v for k, v in legacy.items() if k != "arm"}
    _raises(
        RetrievalRecordError,
        lambda: RetrievalRunRecord.from_dict(incomplete),
        match="missing field",
    )


def _provenance_from(record) -> dict:
    payload = record.to_dict()
    return {
        "image_emb": payload["image_emb"],
        "text_emb": payload["text_emb"],
        "records": payload["records"],
        "checkpoint": payload["checkpoint"],
        "tokenizer_identifier": payload["tokenizer"]["identifier"],
        "tokenizer_context_length": payload["tokenizer"]["context_length"],
    }


def _outputs_from(record) -> dict:
    return dict(record.to_dict()["outputs"])


def test_make_record_threads_dataset_identity() -> None:
    reference = fx.p1_record()
    provenance = _provenance_from(reference)
    common = dict(
        track="P1",
        claim_scope="frozen_alignment",
        arm=reference.arm,
        query_count=reference.query_count,
        corpus_count=reference.corpus_count,
        outputs=_outputs_from(reference),
        code_sha=reference.code.sha,
        config_digest=config_digest(),
        plan_digest="e" * 64,
    )

    # No identity anywhere: the FairVLMed default the pre-WP7 runs used.
    record = make_record(provenance=provenance, **common)
    assert record.dataset_id == "fairvlmed"
    assert validate_retrieval_record(record) == []

    # Identity recorded in the provenance block (what Bundle.provenance emits).
    from_provenance = make_record(
        provenance=dict(provenance, dataset_id="synthetic-x"), **common
    )
    assert from_provenance.dataset_id == "synthetic-x"

    # An explicit kwarg wins over the block.
    explicit = make_record(
        provenance=dict(provenance, dataset_id="synthetic-x"),
        dataset_id="explicit-y",
        **common,
    )
    assert explicit.dataset_id == "explicit-y"
    assert validate_retrieval_record(explicit) == []
