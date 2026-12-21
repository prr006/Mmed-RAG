"""G-DATASET — Stage 5B engine↔spec wiring: seams, pins, frozen baselines.

Stdlib harness (no pytest). Proves the Stage 5B generalization:

* embedding validation accepts a non-1024 toy binding through the injected
  ``EmbeddingSpec`` seam **without mutating global configuration**;
* ``RECORD_TOTAL`` is derived from the spec and still exactly 10,000;
* ``config_digest()`` is byte-frozen at its pre-5B baseline;
* cross-layer pins from the 5A audit: rankings/summary names agree between
  ``rank_run``/``s4_driver`` and ``spec.artifact_hints``; config split spellings
  equal the spec's; label markers cover the spec's label names;
* ``render_report`` output for fixed inputs hashes to the byte-identical
  FairVLMed baseline (34afadc2… / 9eb23be6…).

Synthetic fixtures only — no research artefacts, rankings, or real data.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from m1 import config
from m1.dataset.fairvlmed import FAIRVLMED
from m1.dataset.spec import EmbeddingSpec
from m1.embedding import bundle as bmod
from m1.embedding.store import EmbeddingStore, StoreError
from m1.embedding.text_extract import (
    TextExtractError,
    assert_context_length,
    check_rows,
    extract,
)
from m1.eval import report as rep
from m1.eval import retrieval as ev
from m1.eval import retrieval_metrics as rm
from m1.eval.partition import _LABEL_MARKERS
from m1.experiment.p2_plan import P2PlanError, build_p2_plan
from m1.experiment.retrieval_run import RECORD_TOTAL
from m1.experiment.s4_driver import config_digest, write_summary
from m1.retrieval.rank_run import RANKINGS_JSONL, K_STORE
from m1.tests import s4_fixtures as fx

GATE = "G-DATASET"

#: Frozen at Stage 5A (pre-5B): a change to this digest is a provenance break.
CONFIG_DIGEST_BASELINE = "0cb14e36198f160f9f2635d1ab7de232510cf2e9e9a4858af783a72255be1e96"

#: Fixed-input report hashes, rendered and verified byte-identical to pre-5B.
REPORT_HASH_P1 = "34afadc2974040561fae0f8fd056455b92b1aa50824faf71abd3334b78fdb0fa"
REPORT_HASH_P2 = "9eb23be613586056d6231c67f9825c67a9ef39cf130eebc91fe51dcaddad30ea"

_TOY_EMBEDDING = EmbeddingSpec(
    model_id="toy",
    display_name="Toy-Embed",
    tokenizer_id="toy-tokenizer",
    dim=8,
    dtype="float32",
    precision="INT8",
    tol=1e-3,
    context_len=16,
    text_count=5,
)


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


# --------------------------------------------------------------------------- #
# frozen baselines: RECORD_TOTAL, config_digest, FairVLMed configuration
# --------------------------------------------------------------------------- #
def test_record_total_derived_from_spec_is_exactly_10000() -> None:
    spec_total = sum(
        FAIRVLMED.eval.expected_counts[k]
        for k in ("train_images", "val_images", "test_images_full")
    )
    assert spec_total == 10_000
    assert RECORD_TOTAL == spec_total == 10_000
    # the re-export the rest of the engine reads is the same object/value
    assert config.EXPECTED_COUNTS is FAIRVLMED.eval.expected_counts
    assert config.EXPECTED_COUNTS["train_images"] == 7_000
    assert config.EXPECTED_COUNTS["test_images_full"] == 2_000
    assert config.EXPECTED_COUNTS["test_images"] == 713


def test_config_digest_matches_pre5b_baseline() -> None:
    assert config_digest() == CONFIG_DIGEST_BASELINE


def test_existing_fairvlmed_binding_values_unchanged() -> None:
    assert config.EMBED_DIM == 1024 == FAIRVLMED.embedding.dim
    assert config.EMBED_DTYPE == FAIRVLMED.embedding.dtype == "float32"
    assert config.EMBED_TOL == FAIRVLMED.embedding.tol == 1e-5
    assert config.TEXT_COUNT == FAIRVLMED.embedding.text_count == 7_000
    assert config.TEXT_CONTEXT_LEN == FAIRVLMED.embedding.context_len == 77
    assert K_STORE == FAIRVLMED.retrieval.k_store == 15
    assert config.SUBGROUP_KEYS == FAIRVLMED.eval.subgroup_keys


# --------------------------------------------------------------------------- #
# cross-layer pins (5A gaps)
# --------------------------------------------------------------------------- #
def test_artifact_names_agree_across_layers() -> None:
    assert RANKINGS_JSONL == FAIRVLMED.artifact_hints.rankings == "rankings.jsonl"
    with tempfile.TemporaryDirectory(prefix="m1-5b-") as tmp:
        path, _digest = write_summary(Path(tmp), {"x": 1})
    assert path.name == FAIRVLMED.artifact_hints.summary == "summary.json"


def test_config_split_spellings_equal_the_spec() -> None:
    assert config.TRAIN == FAIRVLMED.splits.train == "training"
    assert config.VAL == FAIRVLMED.splits.validation == "validation"
    assert config.TEST == FAIRVLMED.splits.test == "test"
    assert config.SPLIT_ALIASES is FAIRVLMED.splits.aliases
    assert config.RESERVED_SPLITS is FAIRVLMED.splits.reserved


def test_label_markers_and_label_name_cover_the_spec() -> None:
    spec_names = {f.name.casefold() for f in FAIRVLMED.labels}
    assert spec_names <= set(_LABEL_MARKERS)
    assert set(_LABEL_MARKERS) == {
        "label", "glaucoma", "target", "class_id", "ground_truth",
    }
    assert ev.LABEL_NAME == FAIRVLMED.labels[0].name == "glaucoma"
    assert rm.LABEL_NAME == ev.LABEL_NAME


def test_plan_metric_reads_the_spec() -> None:
    records = fx.parse_records(fx.records_rows(4, 2, 3))
    plan = build_p2_plan(
        records=records,
        image_artifact_sha256="a" * 64,
        config_digest="b" * 64,
        strict=False,
    )
    assert plan.metric == FAIRVLMED.retrieval.metric == "cosine"
    assert plan.k_store == K_STORE


# --------------------------------------------------------------------------- #
# toy binding: non-1024 dimensions through the injected seam (no globals touched)
# --------------------------------------------------------------------------- #
def _artifact_info(shape: tuple[int, int]) -> object:
    from m1.embedding.artifacts import ArtifactInfo

    return ArtifactInfo(
        path=Path("/toy/embeddings.npy"),
        role="image",
        shape=shape,
        dtype="float32",
        nbytes=shape[0] * shape[1] * 4,
        data_offset=0,
        file_sha256="e" * 64,
        array_sha256="f" * 64,
    )


def test_store_seam_accepts_toy_dim_and_refuses_mismatch() -> None:
    records = fx.parse_records(fx.records_rows(4, 2, 3))
    toy_ok = EmbeddingStore(
        artifact=_artifact_info((9, 8)), records=records, embedding=_TOY_EMBEDDING,
    )
    assert toy_ok.embedding.dim == 8

    _raises(
        StoreError,
        lambda: EmbeddingStore(artifact=_artifact_info((9, 8)), records=records),
        match="EMBED_DIM 1024",
    )
    _raises(
        StoreError,
        lambda: EmbeddingStore(
            artifact=_artifact_info((9, 1024)), records=records, embedding=_TOY_EMBEDDING,
        ),
        match="EMBED_DIM 8",
    )
    # split guards are unchanged under injection
    _raises(StoreError, lambda: toy_ok.split_view("validation"), match="forbidden")


def test_text_extract_seam_accepts_toy_dim_and_context() -> None:
    rows = fx.unit_rows(3, 8)
    assert check_rows(rows, dim=8) <= _TOY_EMBEDDING.tol
    _raises(TextExtractError, lambda: check_rows(rows), match="expected EMBED_DIM 1024")
    _raises(
        TextExtractError,
        lambda: check_rows([[1.0] * 8], dim=8, tol=1e-9),
        match="exceeds EMBED_TOL",
    )

    class _Tok:
        context_length = 16

    assert assert_context_length(_Tok(), expected=_TOY_EMBEDDING.context_len) == 16
    _raises(
        TextExtractError,
        lambda: assert_context_length(_Tok()),
        match="TEXT_CONTEXT_LEN 77",
    )

    def encode(texts):
        return [fx.unit_rows(1, 8)[0] for _ in texts]

    result = extract(["a", "b"], encode, dim=8, context=16)
    assert len(result.rows) == 2 and len(result.rows[0]) == 8


def test_bundle_seam_validates_a_toy_payload_without_globals() -> None:
    with tempfile.TemporaryDirectory(prefix="m1-5b-") as tmp:
        image_spec, _info = fx.artifact(Path(tmp), fx.unit_rows(9, 8))
        recs_rows = fx.records_rows(4, 2, 3)
        recs = fx.parse_records(recs_rows)
        csv = fx.csv_rows(recs)
        text_spec, _tinfo = fx.artifact(
            Path(tmp), fx.unit_rows(5, 8), name="text_embeddings.npy", role="text",
        )
        common = dict(
            image_spec=image_spec,
            record_rows=recs_rows,
            csv_rows=csv,
            records_path="/derived/records.json",
            records_sha256="a" * 64,
            checkpoint_identifier="toy",
            checkpoint_sha256="b" * 64,
            checkpoint_verified=False,
            text_spec=text_spec,
        )

        # toy binding: dim 8 + text_count 5 accepted; provenance echoes the spec
        bundle = bmod.build_bundle(embedding=_TOY_EMBEDDING, **common)
        prov = bundle.provenance()
        assert prov["embed_dim"] == 8
        assert prov["embed_dtype"] == "float32"
        assert prov["embed_tol"] == _TOY_EMBEDDING.tol
        assert bundle.embedding is _TOY_EMBEDDING
        assert bundle.store.embedding is _TOY_EMBEDDING

        # FairVLMed defaults refuse the same payload — validation not weakened
        no_text = {k: v for k, v in common.items() if k != "text_spec"}
        _raises(
            bmod.BundleError,
            lambda: bmod.build_bundle(text_spec=text_spec, **no_text),
            match="TEXT_COUNT",
        )
        _raises(
            StoreError,
            lambda: bmod.build_bundle(**no_text),
            match="EMBED_DIM 1024",
        )


def test_p2_plan_toy_counts_without_global_mutation() -> None:
    before = dict(config.EXPECTED_COUNTS)
    records = fx.parse_records(fx.records_rows(4, 2, 3))

    # default (FairVLMed counts) still refuses toy records — refusal preserved
    _raises(
        P2PlanError,
        lambda: build_p2_plan(
            records=records, image_artifact_sha256="a" * 64,
            config_digest="b" * 64, strict=True,
        ),
        match="protocol requires",
    )

    toy_counts = {"train_images": 4, "test_images_full": 3}
    plan = build_p2_plan(
        records=records, image_artifact_sha256="a" * 64,
        config_digest="b" * 64, strict=True, expected_counts=toy_counts,
    )
    assert len(plan.corpus_ids) == 4 and len(plan.query_ids) == 3

    # globals untouched and still the spec's own mapping
    assert config.EXPECTED_COUNTS == before
    assert config.EXPECTED_COUNTS is FAIRVLMED.eval.expected_counts


# --------------------------------------------------------------------------- #
# report: fixed-input text hashes (byte-identical FairVLMed rendering)
# --------------------------------------------------------------------------- #
def _report_provenance() -> dict:
    return {
        "image_emb": fx.payload_ref(10_000),
        "records": {"path": "/derived/records.csv", "file_sha256": "c" * 64, "count": 10_000},
        "checkpoint": {"identifier": "RN50-CC12M", "sha256": "d" * 64, "verified": True},
        "text_emb": fx.payload_ref(
            config.TEXT_COUNT, name="text_embeddings.npy", digest="9" * 64,
        ),
    }


def _report_summary(track: str) -> dict:
    if track == "P1":
        return {
            "claim_scope": "frozen_alignment",
            "n_queries": 7_000,
            "endpoints": {key: 0.5 for key in rm.ENDPOINT_KEYS},
            "diagnostics": {"ndcg@10": 0.42},
        }
    return {"claim_scope": "knn_confirmatory", "n_queries": 2_000, "auroc": 0.61}


def test_report_fixed_input_text_hash_unchanged() -> None:
    for track, expected in (("P1", REPORT_HASH_P1), ("P2", REPORT_HASH_P2)):
        text = rep.render_report(
            track=track,
            summary=_report_summary(track),
            provenance=_report_provenance(),
            verification=["make m1-verify: 339 tests, 8 gates, 0 failures"],
            deviations=["text tower ran at batch 32 (recorded deviation)"],
        )
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert digest == expected, f"{track} report hash drifted: {digest}"
    # subset description still rendered from the spec count, never the key name
    text = rep.render_report(
        track="P1",
        summary=_report_summary("P1"),
        provenance=_report_provenance(),
        verification=["x"],
    )
    assert "The 713-image secondary endpoint is **inactive**" in text
    assert config.SUBSET_713 not in text
