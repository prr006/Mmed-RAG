"""G-RETR / G-DATA — the P1 preparation adapter validates before anything is ranked.

P1 as approved (``docs/S4_RETRIEVAL_PLAN.md`` §5.2) is **image→report retrieval**: the 7,000
training *image* embeddings are the queries, the 7,000 training *text* embeddings are the
corpus, and each image's only relevant document is its paired report. Nothing is fitted and
nothing is held out, so the adapter's whole job is refusal: an artefact that does not match
its own manifest, an annotation that does not reconcile with the records, a text payload whose
row order nobody pinned, a namespace that overlaps — each must stop the run *before* a plan
exists.

The direction is asserted explicitly, not merely by id disjointness: a query id must resolve
to an image row, a corpus id must resolve to a text row, and the two must name the same
annotation filename.

Two tests run the adapter against manifests built by the **real producers** — 
:func:`m1.embedding.text_extract.build_manifest` and
:meth:`m1.embedding.bundle.Bundle.provenance` — so schema drift in either producer fails here
rather than on the operator's machine.

The fixtures are small — a handful of full-width rows — because the adapter's arithmetic
(alignment, namespaces, pairing) is independent of the 7,000 × 1,024 production payload. The
manifests they write mirror the real producers (``m1.embedding.text_extract.build_manifest``
and the two shapes ``m1.embedding.bundle.Bundle.provenance`` / ``tools/s4_benchmark.py``
write), so schema drift shows up here. No test ranks, trains, or reads a test label.
"""

from __future__ import annotations

import io
import json
import tempfile
from contextlib import contextmanager, redirect_stderr
from pathlib import Path
from typing import Iterator, Sequence

from m1 import config
from m1.embedding import text_extract as te
from m1.embedding.alignment import AlignmentError, build_alignment
from m1.embedding.artifacts import ArtifactError, sha256_file
from m1.embedding.bundle import Bundle
from m1.embedding.store import EmbeddingStore
from m1.embedding.text_extract import TEXT_SCHEMA as TEXT_MANIFEST_SCHEMA
from m1.experiment.s4_driver import config_digest
from m1.retrieval.rank_run import K_STORE, plan_fingerprint
from m1.tests import s4_fixtures as fx
from tools import s4_prepare_p1 as adapter
from tools.s4_prepare_p1 import (
    P1Expectations,
    PrepareError,
    prepare_p1,
    read_annotation_rows,
    text_order_digest,
    training_order,
    write_preparation,
)

GATE = "G-RETR"

CHECKPOINT = "3c35fde8157cb414d4c6d04be39c69d16077b4ba8c604d1549f1f7511df16972"
#: The commit this tree is at: ``provenance.code_sha`` is ``git rev-parse HEAD`` at extraction
#: time, so a fixture that claims provenance must carry a real, verifiable commit id.
CURRENT_COMMIT = adapter._git("rev-parse", "HEAD") or "unknown"
TRAIN, VAL, TEST = 4, 2, 2
IMAGE_COUNT = TRAIN + VAL + TEST


#: The frozen image manifest exactly as it is shipped (observed in production). It carries no
#: schema id and no payload digest block: the payload is bound by the §8.2 approved digest and
#: every claim below is checked against the artefacts on disk.
PRODUCTION_IMAGE_MANIFEST: dict = {
    "config": {
        "model": "RN50",
        "checkpoint_sha256": (
            "3c35fde8157cb414d4c6d04be39c69d16077b4ba8c604d1549f1f7511df16972"
        ),
        "precision": "FP32",
        "batch_size": 8,
        "embedding_dimension": 1024,
        "total_images": 10000,
        "splits": {"Training": 7000, "Validation": 1000, "Test": 2000},
    },
    "records_sha256": "84be486b2b919331e10b5578f84b7fe17e1e76955c74d56e694f62a7ff6f2b12",
    "processed_count": 10000,
    "status": "COMPLETE",
}


def _scaled_production_manifest(records_path: Path) -> dict:
    """The production manifest scaled to the synthetic fixture — only counts and hashes differ."""
    doc = json.loads(json.dumps(PRODUCTION_IMAGE_MANIFEST))
    doc["config"]["total_images"] = IMAGE_COUNT
    doc["config"]["splits"] = {"Training": TRAIN, "Validation": VAL, "Test": TEST}
    doc["processed_count"] = IMAGE_COUNT
    doc["records_sha256"] = sha256_file(records_path)
    return doc


def _set_dotted(document: dict, path: str, value: object) -> None:
    parts = path.split(".")
    target = document
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = value


class Raises:
    """A stdlib ``pytest.raises`` stand-in that keeps the exception for inspection."""

    def __init__(self, kind: type[BaseException]) -> None:
        self.kind = kind
        self.value: BaseException | None = None

    def __enter__(self) -> "Raises":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            raise AssertionError(f"expected {self.kind.__name__}, nothing was raised")
        if not issubclass(exc_type, self.kind):
            return False
        self.value = exc
        return True


@contextmanager
def _patched(**values: object) -> Iterator[None]:
    """Temporarily replace module-level approved digests, then restore them."""
    original = {name: getattr(adapter, name) for name in values}
    try:
        for name, value in values.items():
            setattr(adapter, name, value)
        yield
    finally:
        for name, value in original.items():
            setattr(adapter, name, value)


# --------------------------------------------------------------------------- #
# Fixtures — the manifests mirror the real producers
# --------------------------------------------------------------------------- #
def _write_csv(path: Path, rows: Sequence[dict]) -> Path:
    body = "\n".join(["filename,use"] + [f"{row['filename']},{row['use']}" for row in rows]) + "\n"
    path.write_bytes(body.encode("utf-8"))
    return path


def _image_manifest(
    path: Path,
    spec,
    *,
    checkpoint: str = CHECKPOINT,
    digest: str | None = None,
    style: str = "payload_model",
    schema: str | None = None,
    payload_path: Path | None = None,
    count: int | None = None,
    shape: list[int] | None = None,
) -> Path:
    """The image manifest: one of the two structures this codebase writes."""
    payload = {
        "file_sha256": digest or spec.file_sha256,
        "shape": shape if shape is not None else list(spec.expected_shape),
        "dtype": config.EMBED_DTYPE,
        "count": spec.expected_shape[0] if count is None else count,
    }
    if payload_path is not None:
        payload["path"] = str(payload_path)
    if style == "bundle":
        doc = {
            "schema": schema or "m1.s4.bundle/1",
            "image_emb": payload,
            "checkpoint": {"identifier": "RN50-CC12M", "sha256": checkpoint, "verified": True},
        }
    else:
        doc = {
            "payload": payload,
            "model": {"identifier": "RN50-CC12M", "checkpoint_sha256": checkpoint},
        }
        if schema is not None:
            doc["schema"] = schema
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _text_manifest(
    path: Path,
    spec,
    *,
    text_path: Path | None = None,
    checkpoint: str = CHECKPOINT,
    digest: str | None = None,
    schema: str | None = TEXT_MANIFEST_SCHEMA,
    tokens: dict | None = None,
    context: int = config.TEXT_CONTEXT_LEN,
    order_digest: str | None = None,
    code_sha: str | None = None,
) -> Path:
    """The text manifest exactly as :func:`m1.embedding.text_extract.build_manifest` writes it."""
    count = spec.expected_shape[0]
    doc = {
        "payload": {
            "path": str(text_path) if text_path is not None else str(spec.path),
            "file_sha256": digest or spec.file_sha256,
            "shape": list(spec.expected_shape),
            "dtype": config.EMBED_DTYPE,
            "count": count,
        },
        "model": {
            "identifier": "RN50-CC12M",
            "checkpoint_sha256": checkpoint,
            "tokenizer": "open_clip:RN50",
            "tokenizer_context_length": context,
            "expected_context_length": config.TEXT_CONTEXT_LEN,
            "image_run_context_length": config.TEXT_CONTEXT_LEN,
        },
        "encoding": {"function": "model.encode_text(tokens, normalize=True)", "batch": 64,
                     "batches": 1, "seed": 20251219, "worst_norm_deviation": 0.0},
        "tokens": tokens if tokens is not None else
        {"n": count, "n_truncated": 0, "max_tokens": 12, "histogram": {"12": count}},
        "provenance": {"code_sha": CURRENT_COMMIT if code_sha is None else code_sha,
                       "wall_clock_s": 1.5},
    }
    if schema is not None:
        doc["schema"] = schema
    if order_digest is not None:
        doc["texts_sha256"] = order_digest
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _token_stats(
    path: Path,
    spec,
    *,
    digest: str | None = None,
    n: int | None = None,
    truncated: int = 0,
    histogram: dict | None = None,
    extra: dict | None = None,
) -> Path:
    count = spec.expected_shape[0] if n is None else n
    doc = {
        "file_sha256": digest or spec.file_sha256,
        "n": count,
        "n_truncated": truncated,
        "max_tokens": config.TEXT_CONTEXT_LEN + truncated,
        "histogram": histogram if histogram is not None
        else {str(config.TEXT_CONTEXT_LEN): count - truncated, "0": truncated},
    }
    doc.update(extra or {})
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _dataset(
    root: Path,
    *,
    records_order: Sequence[int] | None = None,
    csv_order: Sequence[int] | None = None,
    image: dict | None = None,
    text: dict | None = None,
    stats: dict | None = None,
    image_style: str = "payload_model",
    log_mutations: dict | None = None,
) -> dict:
    """A complete synthetic P1 input set: payloads, records, CSV, manifests, sidecar."""
    root = Path(root)
    record_rows = fx.records_rows(TRAIN, VAL, TEST)
    if records_order is not None:
        record_rows = [record_rows[index] for index in records_order]
    records_path = root / "records.json"
    records_path.write_text(json.dumps(record_rows), encoding="utf-8")

    csv_rows = fx.csv_rows(fx.records(TRAIN, VAL, TEST))
    if csv_order is not None:
        csv_rows = [csv_rows[index] for index in csv_order]
    annotations = _write_csv(root / "data_summary.csv", csv_rows)

    image_spec, _ = fx.artifact(root, fx.unit_rows(IMAGE_COUNT, config.EMBED_DIM))
    text_path = root / "text_embeddings.npy"
    text_spec, _ = fx.artifact(
        root, fx.unit_rows(TRAIN, config.EMBED_DIM), name="text_embeddings.npy", role="text"
    )
    inputs = {
        "images": root / "embeddings.npy",
        "records_path": records_path,
        "image_manifest": _image_manifest(
            root / "manifest.json", image_spec, payload_path=image_spec.path, **(image or {})
        ),
        "annotations": annotations,
        "text_embeddings": text_path,
        "text_manifest": _text_manifest(
            root / "text_manifest.json", text_spec, text_path=text_path, **(text or {})
        ),
        "token_stats": _token_stats(root / "token_stats.correction.json", text_spec, **(stats or {})),
        "checkpoint_sha256": CHECKPOINT,
        "expectations": P1Expectations.synthetic(text_count=TRAIN, image_count=IMAGE_COUNT),
    }
    if image_style == "extraction_log":
        manifest = _scaled_production_manifest(records_path)
        for path, value in (log_mutations or {}).items():
            _set_dotted(manifest, path, value)
        inputs["image_manifest"].write_text(json.dumps(manifest), encoding="utf-8")
        inputs["expectations"] = P1Expectations.synthetic(
            text_count=TRAIN,
            image_count=IMAGE_COUNT,
            image_payload_sha256=sha256_file(inputs["images"]),
        )
    return inputs


def _prep(**kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        return prepare_p1(**_dataset(Path(tmp), **kwargs))


def _training_names() -> tuple[str, ...]:
    return tuple(entry.filename for entry in fx.records(TRAIN, VAL, TEST).of_split(config.TRAIN))


def _base(prep) -> int:
    return prep.corpus_id_base


# --------------------------------------------------------------------------- #
# 1. A valid preparation, in the approved orientation
# --------------------------------------------------------------------------- #
def test_valid_preparation_builds_plan_pairs_and_report():
    prep = _prep()

    # counts: 4 image queries against 4 text documents
    assert prep.query_count == TRAIN and prep.corpus_count == TRAIN
    assert len(prep.pairs) == TRAIN
    assert prep.text_order == _training_names()
    assert prep.text_order_digest == text_order_digest(prep.text_order)

    report = prep.report
    assert report["schema"] == "m1.s4.p1_prepare/1"
    assert report["orientation"]["query"].startswith("image embeddings")
    assert report["orientation"]["corpus"].startswith("text embeddings")
    assert report["ranking_executed"] is False
    assert report["writes_to_inputs"] is False
    assert report["namespaces"]["disjoint"] is True
    assert report["namespaces"]["corpus_id_base"] == IMAGE_COUNT
    assert report["counts"]["image_rows"] == IMAGE_COUNT
    assert report["counts"]["text_rows"] == TRAIN
    assert report["counts"]["records"] == IMAGE_COUNT
    assert report["counts"]["annotation_rows"] == IMAGE_COUNT
    assert report["counts"]["queries"] == TRAIN
    assert report["counts"]["corpus"] == TRAIN
    assert report["counts"]["split_counts"] == prep.alignment.counts()
    assert sum(report["counts"]["split_counts"].values()) == IMAGE_COUNT
    # validation is a reserved split: present in the records, absent from P1 by construction
    assert report["counts"]["forbidden_present"] == {config.VAL: VAL}
    assert any("reserved split" in line for line in prep.deviations)
    assert report["inputs"]["images"]["sha256"] == prep.image.file_sha256
    assert report["inputs"]["text_embeddings"]["sha256"] == prep.text.file_sha256
    assert report["checkpoint"]["matches_plan_8_2"] is True

    # the plan is a real RankingPlan carrying the *text* digest as the corpus artefact
    assert prep.plan.track == "P1"
    assert prep.plan.corpus_artifact_sha256 == prep.text.file_sha256
    assert prep.plan.corpus_fingerprint == plan_fingerprint(prep.corpus_ids)
    assert prep.plan.query_fingerprint == plan_fingerprint(prep.query_ids)
    assert prep.plan.k_store == K_STORE
    assert prep.plan.chunk_queries == config.CHUNK_ROWS
    assert prep.plan.config_digest == config_digest()
    assert prep.plan.digest == _prep().plan.digest  # deterministic

    # unresolved schema items are recorded, never silently absorbed
    assert any("text payload digest" in item for item in report["unresolved"])
    assert any("image manifest identity" in item for item in report["unresolved"])
    assert any("token-statistics sidecar" in item for item in report["unresolved"])
    # the text order is attributed to the extractor, and the payload is bound to the manifest
    assert report["text_order"]["source"] == "annotation CSV, training rows, file order"
    assert report["text_order"]["extraction_code_sha"] == CURRENT_COMMIT
    assert report["text_order"]["code_sha_verified"] is True
    assert report["text_order"]["provenance"]["extractor_files_unchanged"] is True
    assert report["text_order"]["provenance"]["recorded"] == CURRENT_COMMIT
    assert report["text_order"]["provenance"]["head"] == CURRENT_COMMIT
    assert report["text_order"]["records_order_agrees"] is True
    assert report["text_order"]["pinned_by_manifest"] is False


# --------------------------------------------------------------------------- #
# 2. The direction itself: images are queries, texts are the corpus
# --------------------------------------------------------------------------- #
def test_image_embeddings_are_the_queries():
    prep = _prep()

    # a query id is an image row: in range, and it names an annotation filename
    assert prep.query_ids == tuple(prep.records.row_of(name) for name in prep.text_order)
    for query_id in prep.query_ids:
        assert 0 <= prep.image_row_of(query_id) < prep.image.shape[0]
        assert prep.query_filename(query_id) in prep.records.filenames()
    # and no query id is a corpus id
    assert not set(prep.query_ids) & set(prep.corpus_ids)
    # a corpus id is *not* an image row: it cannot be resolved as one beyond the image
    assert min(prep.corpus_ids) >= prep.image.shape[0]


def test_text_embeddings_are_the_corpus():
    prep = _prep()

    # corpus ids are text rows, offset by the image row count
    assert prep.corpus_ids == tuple(
        _base(prep) + index for index in range(prep.text_order.__len__())
    )
    for corpus_id in prep.corpus_ids:
        assert 0 <= prep.text_row_of(corpus_id) < prep.text.shape[0]
        assert prep.document_filename(corpus_id) in prep.text_order
    # the corpus artefact is the text payload, never the image payload
    assert prep.plan.corpus_artifact_sha256 == prep.text.file_sha256
    assert prep.plan.corpus_artifact_sha256 != prep.image.file_sha256


def test_pairs_map_each_image_query_to_its_paired_text_document():
    prep = _prep()

    for row in prep.pair_rows():
        assert row["filename"] == prep.query_filename(row["query_id"])
        assert row["filename"] == prep.document_filename(row["corpus_id"])
        assert row["image_row"] == row["query_id"]
        assert row["text_row"] == prep.text_row_of(row["corpus_id"])
    assert [(int(pair.query), int(pair.document)) for pair in prep.pairs] == list(
        zip(prep.query_ids, prep.corpus_ids)
    )


def test_the_orientation_is_not_inverted():
    prep = _prep()

    # inverting the namespaces must not type-check: a query id is not a text row
    with Raises(PrepareError) as caught:
        prep.text_row_of(prep.query_ids[0])
    assert "not a text row" in str(caught.value)
    # a corpus id is out of the image row range
    with Raises(PrepareError) as caught:
        prep.image_row_of(prep.corpus_ids[0])
    assert "not an image row" in str(caught.value)
    # and the plan's corpus digest is the text payload's, not the image payload's
    assert prep.plan.corpus_artifact_sha256 == prep.text.file_sha256
    assert prep.report["inputs"]["text_embeddings"]["sha256"] == prep.text.file_sha256


# --------------------------------------------------------------------------- #
# 3. Alignment is by filename, never by position
# --------------------------------------------------------------------------- #
def test_alignment_follows_filenames_not_file_order():
    straight = _prep()
    reversed_prep = _prep(records_order=list(range(IMAGE_COUNT))[::-1])

    assert reversed_prep.text_order == straight.text_order
    # the corpus is defined by the text rows, so it is unchanged ...
    assert reversed_prep.corpus_ids == straight.corpus_ids
    # ... while the image rows, and therefore the queries, move
    assert reversed_prep.query_ids != straight.query_ids
    for row in reversed_prep.pair_rows():
        assert reversed_prep.records.row_of(row["filename"]) == row["query_id"]
        assert reversed_prep.text_order.index(row["filename"]) + IMAGE_COUNT == row["corpus_id"]


def test_pairing_survives_a_record_permutation():
    for kwargs in ({}, {"records_order": [3, 0, 7, 5, 1, 6, 2, 4]}):
        prep = _prep(**kwargs)
        for row in prep.pair_rows():
            assert prep.records.entries[row["query_id"]].filename == row["filename"]
            assert prep.text_order[row["text_row"]] == row["filename"]


# --------------------------------------------------------------------------- #
# 4. CSV order sets the text rows
# --------------------------------------------------------------------------- #
def test_csv_order_defines_the_text_rows():
    straight = _prep()
    rotated = _prep(csv_order=[1, 0, 2, 3, 4, 5, 6, 7])

    assert rotated.text_order == (straight.text_order[1], straight.text_order[0],
                                  straight.text_order[2], straight.text_order[3])
    assert rotated.text_order_digest != straight.text_order_digest
    # corpus ids are the text rows in order, so their sequence is unchanged ...
    assert rotated.corpus_ids == straight.corpus_ids
    assert rotated.plan.corpus_fingerprint == straight.plan.corpus_fingerprint
    # ... while the image queries follow the CSV, so the pairing and its fingerprint move
    assert rotated.query_ids != straight.query_ids
    assert rotated.plan.query_fingerprint != straight.plan.query_fingerprint
    assert rotated.pair_rows()[0]["filename"] == straight.pair_rows()[1]["filename"]
    assert rotated.pair_rows()[0]["corpus_id"] == straight.corpus_ids[0]


def test_training_order_reads_the_csv_order():
    rows = fx.csv_rows(fx.records(TRAIN, VAL, TEST))
    assert training_order(rows) == tuple(
        row["filename"] for row in rows if row["use"] == "Training"
    )
    with tempfile.TemporaryDirectory() as tmp:
        read = read_annotation_rows(_write_csv(Path(tmp) / "a.csv", rows))
        assert [row["filename"] for row in read] == [row["filename"] for row in rows]
        assert [row["use"] for row in read] == [row["use"] for row in rows]


def test_annotation_csv_without_the_use_column_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.csv"
        path.write_text("filename,split\ndata_00000.npz,Training\n", encoding="utf-8")
        with Raises(PrepareError) as caught:
            read_annotation_rows(path)
        assert "missing column" in str(caught.value)


def test_records_order_disagreement_is_explained_not_refused():
    """records.json order is irrelevant: text rows follow the CSV, images join by filename."""
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp), records_order=list(range(IMAGE_COUNT))[::-1])
        prep = prepare_p1(**inputs)

        assert prep.report["text_order"]["records_order_agrees"] is False
        assert any(
            "order the training rows differently" in note for note in prep.report["notes"]
        )
        assert any("row-order documentation" in item for item in prep.unresolved)
        # the pairing is still correct, by filename, on both sides
        for row in prep.pair_rows():
            assert prep.records.entries[row["query_id"]].filename == row["filename"]
            assert prep.text_order[row["text_row"]] == row["filename"]
        # and it is not a deviation: nothing was accepted that needs excusing
        assert not any("differently" in deviation for deviation in prep.deviations)


# --------------------------------------------------------------------------- #
# 5. Duplicate, missing and unexpected records
# --------------------------------------------------------------------------- #
def test_duplicate_record_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        rows = json.loads(inputs["records_path"].read_text(encoding="utf-8"))
        rows.append(dict(rows[0]))
        inputs["records_path"].write_text(json.dumps(rows), encoding="utf-8")
        with Raises(AlignmentError) as caught:
            prepare_p1(**inputs)
        assert caught.value.kind == "duplicate_records"


def test_duplicate_annotation_row_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        rows = list(fx.csv_rows(fx.records(TRAIN, VAL, TEST)))
        rows.append(dict(rows[0]))
        _write_csv(inputs["annotations"], rows)
        with Raises(AlignmentError) as caught:
            prepare_p1(**inputs)
        assert caught.value.kind == "duplicate_csv"


def test_record_without_annotation_row_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        rows = list(fx.csv_rows(fx.records(TRAIN, VAL, TEST)))
        _write_csv(inputs["annotations"], rows[:-1])
        with Raises(AlignmentError) as caught:
            prepare_p1(**inputs)
        assert caught.value.kind == "extra_record"


def test_annotation_row_without_record_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        rows = list(fx.csv_rows(fx.records(TRAIN, VAL, TEST)))
        rows.append({"filename": "data_99999.npz", "use": "Training"})
        _write_csv(inputs["annotations"], rows)
        with Raises(AlignmentError) as caught:
            prepare_p1(**inputs)
        assert caught.value.kind == "missing_record"


def test_split_disagreement_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        rows = [dict(row) for row in fx.csv_rows(fx.records(TRAIN, VAL, TEST))]
        rows[0]["use"] = "Validation"
        _write_csv(inputs["annotations"], rows)
        with Raises(AlignmentError) as caught:
            prepare_p1(**inputs)
        assert caught.value.kind == "split_mismatch"


def test_unknown_annotation_use_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        rows = [dict(row) for row in fx.csv_rows(fx.records(TRAIN, VAL, TEST))]
        rows[0]["use"] = "Holdout"
        _write_csv(inputs["annotations"], rows)
        with Raises(AlignmentError) as caught:
            prepare_p1(**inputs)
        assert caught.value.kind == "unknown_use"


def test_text_row_count_must_match_the_training_rows():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        spec, _ = fx.artifact(Path(tmp), fx.unit_rows(IMAGE_COUNT, config.EMBED_DIM),
                              name="text_embeddings.npy", role="text")
        inputs["text_manifest"] = _text_manifest(Path(tmp) / "t.json", spec)
        inputs["token_stats"] = _token_stats(Path(tmp) / "s.json", spec)
        inputs["expectations"] = P1Expectations.synthetic(
            text_count=IMAGE_COUNT, image_count=IMAGE_COUNT
        )
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "training rows" in str(caught.value)


# --------------------------------------------------------------------------- #
# 6. Digest, shape and dtype
# --------------------------------------------------------------------------- #
def test_image_digest_mismatch_is_refused():
    with Raises(ArtifactError):
        _prep(image={"digest": "0" * 64})


def test_text_digest_mismatch_is_refused():
    with Raises(ArtifactError):
        _prep(text={"digest": "1" * 64})


def test_image_shape_mismatch_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        inputs["expectations"] = P1Expectations.synthetic(
            text_count=TRAIN, image_count=IMAGE_COUNT - 1
        )
        with Raises(ArtifactError):
            prepare_p1(**inputs)


def test_wrong_dtype_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        fx.write_npy(inputs["images"], fx.unit_rows(IMAGE_COUNT, config.EMBED_DIM), dtype="<f8")
        with Raises(ArtifactError):
            prepare_p1(**inputs)


def test_truncated_payload_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        path = inputs["images"]
        data = path.read_bytes()
        path.write_bytes(data[: len(data) // 2])
        with Raises(ArtifactError):
            prepare_p1(**inputs)


def test_manifest_row_count_must_match_the_payload():
    with Raises(PrepareError) as caught:
        _prep(image={"count": IMAGE_COUNT - 1})
    assert "rows but the payload has" in str(caught.value)


def test_manifest_declared_shape_is_checked():
    with Raises(PrepareError) as caught:
        _prep(image={"shape": [IMAGE_COUNT, config.EMBED_DIM * 2]})
    assert "declares shape" in str(caught.value)


def test_manifest_declared_array_digest_is_checked():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        doc = json.loads(inputs["image_manifest"].read_text(encoding="utf-8"))
        doc["payload"]["array_sha256"] = "0" * 64
        inputs["image_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "array_sha256" in str(caught.value)


def test_manifest_declared_byte_count_is_checked():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        doc = json.loads(inputs["image_manifest"].read_text(encoding="utf-8"))
        doc["payload"]["nbytes"] = 16
        inputs["image_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "data bytes" in str(caught.value)


def test_manifest_declared_dtype_is_checked():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        doc = json.loads(inputs["image_manifest"].read_text(encoding="utf-8"))
        doc["payload"]["dtype"] = "float16"
        inputs["image_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "declares dtype" in str(caught.value)


# --------------------------------------------------------------------------- #
# 7. The frozen image manifest: an extraction log with no payload digest
# --------------------------------------------------------------------------- #
def test_production_image_manifest_is_recognised_exactly():
    """The shipped manifest's own bytes parse into the facts it states — nothing invented."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "manifest.json"
        path.write_text(json.dumps(PRODUCTION_IMAGE_MANIFEST), encoding="utf-8")
        facts = adapter.read_manifest(path, "image", require_identifier=True)

        assert facts.style == "extraction_log"
        assert facts.schema is None
        assert facts.payload_sha256 is None  # the log declares no payload digest
        assert facts.checkpoint_sha256 == PRODUCTION_IMAGE_MANIFEST["config"]["checkpoint_sha256"]
        assert facts.identifier == "RN50"
        log = facts.extraction_log
        assert log is not None
        assert (log.model, log.precision) == ("RN50", "FP32")
        assert (log.embedding_dimension, log.total_images) == (1024, 10000)
        assert dict(log.splits) == {"Training": 7000, "Validation": 1000, "Test": 2000}
        assert log.records_sha256 == PRODUCTION_IMAGE_MANIFEST["records_sha256"]
        assert (log.processed_count, log.status) == (10000, "COMPLETE")


def test_extraction_log_manifest_is_accepted():
    """A complete extraction log drives a full preparation, invariants intact."""
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp), image_style="extraction_log")
        prep = prepare_p1(**inputs)

        schemas = prep.report["schemas"]["image_manifest"]
        assert schemas["style"] == "extraction_log"
        assert schemas["extraction_log"]["splits"] == {
            "Training": TRAIN, "Validation": VAL, "Test": TEST
        }
        assert schemas["extraction_log"]["status"] == "COMPLETE"
        assert prep.report["inputs"]["images"]["sha256"] == sha256_file(inputs["images"])
        # the P1 invariants are untouched by the new manifest shape
        assert prep.report["text_order"]["records_order_agrees"] is True
        assert prep.report["namespaces"]["disjoint"] is True
        assert prep.plan.corpus_artifact_sha256 == prep.text.file_sha256
        for row in prep.pair_rows():
            assert prep.query_filename(row["query_id"]) == row["filename"]
            assert prep.document_filename(row["corpus_id"]) == row["filename"]


def test_extraction_log_values_are_checked():
    """Every claim in the log is fail-closed: mutate one value, get one refusal."""
    cases = {
        "config.model": ("RN34", "config.model"),
        "config.precision": ("FP16", "config.precision"),
        "config.embedding_dimension": (512, "embedding_dimension"),
        "config.total_images": (IMAGE_COUNT - 1, "total_images"),
        "config.splits.Training": (TRAIN - 1, "config.splits"),
        "config.checkpoint_sha256": ("9" * 64, "different checkpoints"),
        "records_sha256": ("1" * 64, "records_sha256"),
        "processed_count": (IMAGE_COUNT - 1, "processed_count"),
        "status": ("PARTIAL", "status"),
    }
    for path, (value, needle) in cases.items():
        with tempfile.TemporaryDirectory() as tmp:
            inputs = _dataset(Path(tmp), image_style="extraction_log",
                              log_mutations={path: value})
            with Raises(PrepareError) as caught:
                prepare_p1(**inputs)
            message = str(caught.value)
            assert needle in message, f"{path}={value!r} refused with: {message}"


def test_extraction_log_status_must_be_complete():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp), image_style="extraction_log",
                          log_mutations={"status": "IN_PROGRESS"})
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "unfinished extraction" in str(caught.value)


def test_extraction_log_split_counts_must_match_the_records():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp), image_style="extraction_log",
                          log_mutations={"config.splits.Validation": VAL + 1})
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "config.splits" in str(caught.value)


def test_extraction_log_records_digest_must_match_the_file():
    """The production records digest against a different records file is refused."""
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp), image_style="extraction_log")
        doc = json.loads(inputs["image_manifest"].read_text(encoding="utf-8"))
        doc["records_sha256"] = PRODUCTION_IMAGE_MANIFEST["records_sha256"]
        inputs["image_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "records_sha256" in str(caught.value)


def test_extraction_log_is_validated_even_beside_a_payload_block():
    """A manifest that declares both is held to both — the log cannot slip past unread."""
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        doc = json.loads(inputs["image_manifest"].read_text(encoding="utf-8"))
        log = _scaled_production_manifest(inputs["records_path"])
        doc.update({"config": log["config"], "records_sha256": log["records_sha256"],
                    "processed_count": log["processed_count"], "status": "ABORTED"})
        inputs["image_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "status" in str(caught.value)

        doc["status"] = "COMPLETE"
        inputs["image_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        prep = prepare_p1(**inputs)
        assert prep.report["schemas"]["image_manifest"]["style"] == "payload_block"
        assert prep.report["schemas"]["image_manifest"]["extraction_log"]["status"] == "COMPLETE"


def test_extraction_log_requires_a_records_digest():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp), image_style="extraction_log")
        doc = json.loads(inputs["image_manifest"].read_text(encoding="utf-8"))
        del doc["records_sha256"]
        inputs["image_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "records_sha256" in str(caught.value)


def test_extraction_log_payload_digest_resolves_to_the_approved_constant():
    """No declared digest ⇒ production binds the payload to §8.2 and hashes it independently."""
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp), image_style="extraction_log")
        inputs["expectations"] = P1Expectations.synthetic(
            text_count=TRAIN, image_count=IMAGE_COUNT, check_approved_digests=True
        )
        with _patched(APPROVED_CHECKPOINT_SHA256=CHECKPOINT):
            with Raises(ArtifactError) as caught:
                prepare_p1(**inputs)
        # the payload is hashed and compared with the approved §8.2 digest, not trusted
        assert "digest mismatch" in str(caught.value)
        assert adapter.APPROVED_IMAGE_PAYLOAD_SHA256 in str(caught.value)


def test_extraction_log_without_any_expected_digest_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp), image_style="extraction_log")
        inputs["expectations"] = P1Expectations.synthetic(
            text_count=TRAIN, image_count=IMAGE_COUNT
        )
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "no payload digest" in str(caught.value)


# --------------------------------------------------------------------------- #
# 8. Manifest schemas: the shaped evidence, and nothing invented
# --------------------------------------------------------------------------- #
def test_image_manifest_from_bundle_provenance_is_accepted():
    """The image manifest as :meth:`Bundle.provenance` writes it — every field verified."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = _dataset(root)
        recs = fx.records(TRAIN, VAL, TEST)
        spec, info = fx.artifact(root, fx.unit_rows(IMAGE_COUNT, config.EMBED_DIM))
        bundle = Bundle(
            image=info,
            alignment=build_alignment(fx.csv_rows(recs), recs),
            store=EmbeddingStore(artifact=info, records=recs),
            text=None,
            checkpoint_identifier="RN50-CC12M",
            checkpoint_sha256=CHECKPOINT,
            checkpoint_verified=True,
            records_path=str(inputs["records_path"]),
            records_sha256=sha256_file(inputs["records_path"]),
        )
        provenance = bundle.provenance()
        doc = {
            "schema": provenance["schema"],
            "image_emb": provenance["image_emb"],
            "checkpoint": provenance["checkpoint"],
        }
        inputs["image_manifest"].write_text(json.dumps(doc), encoding="utf-8")

        prep = prepare_p1(**inputs)
        assert prep.report["schemas"]["image_manifest"]["payload_block"] == "image_emb"
        assert prep.report["schemas"]["image_manifest"]["checkpoint_block"] == "checkpoint"
        assert prep.report["schemas"]["image_manifest"]["schema"] == provenance["schema"]
        assert not any("image manifest identity" in item for item in prep.unresolved)
        # the producer's array digest and byte count were verified against the real payload
        assert prep.image.array_sha256 == provenance["image_emb"]["array_sha256"]
        assert prep.image.nbytes == provenance["image_emb"]["nbytes"]


def test_manifest_written_by_the_real_text_extractor_is_accepted():
    """The text manifest as :func:`build_manifest` writes it, produced here by that function."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = _dataset(root)
        rows = fx.unit_rows(TRAIN, config.EMBED_DIM)
        result = te.ExtractionResult(
            rows=tuple(tuple(row) for row in rows),
            token_stats=te.token_stats([12] * TRAIN),
            batches=1,
            worst_norm_deviation=0.0,
        )
        manifest = te.build_manifest(
            payload_path=inputs["text_embeddings"],
            result=result,
            checkpoint_sha256=CHECKPOINT,
            checkpoint_identifier="RN50-CC12M",
            tokenizer_identifier="open_clip:RN50",
            tokenizer_context=config.TEXT_CONTEXT_LEN,
            token_count=TRAIN,
            batch=64,
            seed=20251219,
            code_sha=CURRENT_COMMIT,
            wall_clock_s=1.0,
            image_run_context=config.TEXT_CONTEXT_LEN,
        )
        inputs["text_manifest"].write_text(json.dumps(manifest), encoding="utf-8")
        # the sidecar must now agree with the producer's token block
        stats = dict(manifest["tokens"])
        stats["file_sha256"] = manifest["payload"]["file_sha256"]
        inputs["token_stats"].write_text(json.dumps(stats), encoding="utf-8")

        prep = prepare_p1(**inputs)
        assert prep.report["schemas"]["text_manifest"]["schema"] == TEXT_MANIFEST_SCHEMA
        assert prep.report["schemas"]["text_manifest"]["code_sha"] == CURRENT_COMMIT
        assert prep.report["text_order"]["extraction_code_sha"] == CURRENT_COMMIT
        assert prep.report["text_order"]["provenance"]["method"].startswith("commit exists")
        assert prep.token_stats["n_truncated"] == manifest["tokens"]["n_truncated"]


def test_image_manifest_without_a_known_block_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        doc = json.loads(inputs["image_manifest"].read_text(encoding="utf-8"))
        doc["features"] = doc.pop("payload")
        inputs["image_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        message = str(caught.value)
        assert "has no payload block" in message
        # the refusal names every shape the adapter does understand
        assert "extraction-log shape" in message


def test_text_manifest_schema_id_is_enforced():
    with Raises(PrepareError) as caught:
        _prep(text={"schema": "m1.s4.image_emb/1"})
    assert "schema" in str(caught.value)


def test_text_manifest_without_schema_id_is_refused():
    with Raises(PrepareError) as caught:
        _prep(text={"schema": None})
    assert "no schema id" in str(caught.value)


def test_payload_path_name_mismatch_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        doc = json.loads(inputs["text_manifest"].read_text(encoding="utf-8"))
        doc["payload"]["path"] = str(Path(tmp) / "some_other_run.npy")
        inputs["text_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "different run" in str(caught.value)


def test_payload_directory_difference_is_reported_not_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        elsewhere = Path(tmp) / "moved"
        elsewhere.mkdir()
        doc = json.loads(inputs["text_manifest"].read_text(encoding="utf-8"))
        doc["payload"]["path"] = str(elsewhere / "text_embeddings.npy")
        inputs["text_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        prep = prepare_p1(**inputs)
        assert any("the directory does not" in note for note in prep.report["notes"])
        assert any("differs from plan §7" in note for note in prep.report["notes"])


def test_text_context_length_must_match_the_image_window():
    with Raises(PrepareError) as caught:
        _prep(text={"context": config.TEXT_CONTEXT_LEN + 1})
    assert "tokenizer_context_length" in str(caught.value)


def test_planned_tokenizer_block_is_also_checked():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        doc = json.loads(inputs["text_manifest"].read_text(encoding="utf-8"))
        doc["tokenizer"] = {"context_length": config.TEXT_CONTEXT_LEN + 1}
        inputs["text_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "tokenizer.context_length" in str(caught.value)


def test_manifest_without_payload_digest_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        doc = json.loads(inputs["image_manifest"].read_text(encoding="utf-8"))
        del doc["payload"]["file_sha256"]
        inputs["image_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "payload digest" in str(caught.value)


def test_manifest_without_checkpoint_identity_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        doc = json.loads(inputs["image_manifest"].read_text(encoding="utf-8"))
        del doc["model"]["checkpoint_sha256"]
        inputs["image_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "checkpoint digest" in str(caught.value)


def test_malformed_manifest_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        inputs["text_manifest"].write_text("{not json", encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "not valid JSON" in str(caught.value)


def test_missing_input_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        inputs["token_stats"] = Path(tmp) / "absent.json"
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "not found" in str(caught.value)


# --------------------------------------------------------------------------- #
# 8. Production defaults and the approved (§8.2) digests
# --------------------------------------------------------------------------- #
def test_production_defaults_pin_every_approved_digest():
    exp = P1Expectations()
    assert exp.is_production() is True
    assert (exp.text_count, exp.image_count, exp.dim) == (
        config.TEXT_COUNT, 10_000, config.EMBED_DIM
    )
    assert exp.check_values is True and exp.check_approved_digests is True
    assert exp.corpus_id_base is None
    assert adapter.APPROVED_IMAGE_PAYLOAD_SHA256 == (
        "F0BC7F10427EF73B6FCDB30E7A5594A7D3ADA46E3712781829C585F2407E4C0D"
    )
    assert adapter.APPROVED_RECORDS_SHA256 == (
        "84be486b2b919331e10b5578f84b7fe17e1e76955c74d56e694f62a7ff6f2b12"
    )
    assert adapter.APPROVED_CHECKPOINT_SHA256 == CHECKPOINT
    assert config.EMBED_DIM == 1024 and config.TEXT_COUNT == 7000


def test_approved_digests_come_from_the_plan_text():
    """The pinned constants are quoted from the approved plan, not invented here."""
    plan = (Path(adapter.__file__).resolve().parents[1]
            / "docs" / "S4_RETRIEVAL_PLAN.md").read_text(encoding="utf-8").lower()
    assert adapter.APPROVED_IMAGE_PAYLOAD_SHA256.lower() in plan
    assert adapter.APPROVED_RECORDS_SHA256.lower() in plan
    assert adapter.APPROVED_CHECKPOINT_SHA256.lower() in plan
    assert "image→report retrieval" in plan


def test_default_expectations_are_the_production_ones():
    """No expectations argument means production counts, so a toy payload is refused."""
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        inputs.pop("expectations")
        with Raises(ArtifactError):
            prepare_p1(**inputs)
def test_checkpoint_mismatch_between_manifests_is_refused():
    with Raises(PrepareError) as caught:
        _prep(text={"checkpoint": "2" * 64})
    assert "different checkpoints" in str(caught.value)


def test_unapproved_checkpoint_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        inputs["checkpoint_sha256"] = "3" * 64
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "approved" in str(caught.value)


def test_pinned_checkpoint_digest_is_enforced():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        inputs["expectations"] = P1Expectations.synthetic(
            text_count=TRAIN, image_count=IMAGE_COUNT, check_approved_digests=True
        )
        # the fixture carries the real approved digest, so pin a different one
        with _patched(APPROVED_CHECKPOINT_SHA256="9" * 64):
            with Raises(PrepareError) as caught:
                prepare_p1(**inputs)
        assert "checkpoint" in str(caught.value)
        assert "8.2" in str(caught.value)


def test_pinned_image_payload_digest_is_enforced():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        inputs["expectations"] = P1Expectations.synthetic(
            text_count=TRAIN, image_count=IMAGE_COUNT, check_approved_digests=True
        )
        with _patched(APPROVED_CHECKPOINT_SHA256=CHECKPOINT):
            with Raises(PrepareError) as caught:
                prepare_p1(**inputs)
        assert "image payload digest" in str(caught.value)


def test_pinned_records_digest_is_enforced():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        inputs["expectations"] = P1Expectations.synthetic(
            text_count=TRAIN, image_count=IMAGE_COUNT, check_approved_digests=True
        )
        image_digest = sha256_file(inputs["images"])
        with _patched(
            APPROVED_CHECKPOINT_SHA256=CHECKPOINT,
            APPROVED_IMAGE_PAYLOAD_SHA256=image_digest,
        ):
            with Raises(PrepareError) as caught:
                prepare_p1(**inputs)
        assert "records digest" in str(caught.value)


# --------------------------------------------------------------------------- #
# 9. Namespaces
# --------------------------------------------------------------------------- #
def test_overlapping_namespaces_are_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        inputs["expectations"] = P1Expectations.synthetic(
            text_count=TRAIN, image_count=IMAGE_COUNT, corpus_id_base=0
        )
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "overlap" in str(caught.value)


def test_ranking_plan_still_rejects_overlap_if_this_layer_relaxes():
    """Belt and braces: the layer below refuses an overlap too."""
    from m1.retrieval.rank_run import RankRunError, RankingPlan

    with Raises(RankRunError):
        RankingPlan(
            track="P1",
            corpus_ids=(0, 1, 2),
            query_ids=(2, 3),
            corpus_artifact_sha256="0" * 64,
            corpus_fingerprint=plan_fingerprint((0, 1, 2)),
            query_fingerprint=plan_fingerprint((2, 3)),
            config_digest=config_digest(),
            k_store=K_STORE,
            chunk_queries=config.CHUNK_ROWS,
        )


# --------------------------------------------------------------------------- #
# 10. Text-order commitment
# --------------------------------------------------------------------------- #
def test_text_order_needs_no_acceptance_flag():
    """The CSV order is authoritative because the extractor wrote it — no operator decision."""
    prep = _prep()
    assert prep.text_order == _training_names()
    assert prep.report["text_order"]["authority"].startswith("tools/s4_extract_text.py")


def test_extraction_provenance_is_a_commit_not_a_content_digest():
    """`code_sha()` is `git rev-parse HEAD`; the adapter verifies it as a commit, not a string."""
    assert len(CURRENT_COMMIT) == 40
    assert all(ch in "0123456789abcdef" for ch in CURRENT_COMMIT)
    proven = adapter.verify_extraction_provenance(CURRENT_COMMIT)
    assert proven.recorded == CURRENT_COMMIT and proven.head == CURRENT_COMMIT
    assert proven.changed_files == ()


def test_recorded_code_sha_of_unknown_is_refused():
    """The extractor falls back to 'unknown'; a manifest carrying it proves nothing."""
    with Raises(PrepareError) as caught:
        _prep(text={"code_sha": "unknown"})
    assert "not a full commit id" in str(caught.value)


def test_short_code_sha_is_refused():
    with Raises(PrepareError) as caught:
        _prep(text={"code_sha": CURRENT_COMMIT[:7]})
    assert "not a full commit id" in str(caught.value)


def test_nonexistent_code_sha_is_refused():
    with Raises(PrepareError) as caught:
        _prep(text={"code_sha": "0" * 40})
    assert "not a commit in this repository" in str(caught.value)


def test_code_sha_that_predates_an_extractor_change_is_refused():
    """A commit whose extractor differs from HEAD cannot describe this tree's extractor."""
    shas = (adapter._git("rev-list", "HEAD") or "").split()
    assert len(shas) > 1, "history must contain the extractor change this test needs"
    stale = None
    for candidate in shas[1:]:
        changed = adapter._git(
            "diff", "--name-only", candidate, "HEAD", "--", *adapter.EXTRACTOR_FILES
        )
        if changed:
            stale = (candidate, changed.split())
            break
    assert stale is not None, "no ancestor changes the extractor; this check is untested"
    commit, files = stale
    with Raises(PrepareError) as caught:
        _prep(text={"code_sha": commit})
    message = str(caught.value)
    assert "extraction code has changed since" in message
    for path in files:
        assert path in message


def test_provenance_fails_closed_when_git_is_unavailable():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        original = adapter._git
        adapter._git = lambda *args: None  # noqa: ARG005 - simulate a missing git
        try:
            with Raises(PrepareError) as caught:
                prepare_p1(**inputs)
        finally:
            adapter._git = original
        assert "git is unavailable" in str(caught.value)


def test_text_manifest_without_provenance_code_sha_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        doc = json.loads(inputs["text_manifest"].read_text(encoding="utf-8"))
        del doc["provenance"]["code_sha"]
        inputs["text_manifest"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "provenance.code_sha" in str(caught.value)


def test_reserved_order_digest_is_verified_when_present():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp), text={"order_digest": text_order_digest(_training_names())})
        prep = prepare_p1(**inputs)
        assert prep.text_order_pinned is True
        assert prep.report["text_order"]["pinned_by_manifest"] is True


def test_wrong_order_digest_is_refused():
    with Raises(PrepareError) as caught:
        _prep(text={"order_digest": "4" * 64})
    assert "does not match" in str(caught.value)


# --------------------------------------------------------------------------- #
# 11. The corrected token-statistics sidecar
# --------------------------------------------------------------------------- #
def test_token_stats_must_reference_the_payload():
    with Raises(PrepareError) as caught:
        _prep(stats={"digest": "5" * 64})
    assert "different payload" in str(caught.value)


def test_token_stats_count_must_match_the_payload():
    with Raises(PrepareError):
        _prep(stats={"n": TRAIN + 3})


def test_token_stats_truncation_must_be_possible():
    with Raises(PrepareError) as caught:
        _prep(stats={"truncated": TRAIN + 1})
    assert "outside 0" in str(caught.value)


def test_token_stats_divergence_needs_a_reason():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        doc = json.loads(inputs["token_stats"].read_text(encoding="utf-8"))
        doc["n_truncated"] = 1
        doc["histogram"] = {str(config.TEXT_CONTEXT_LEN): TRAIN - 1, "0": 1}
        inputs["token_stats"].write_text(json.dumps(doc), encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "silent divergence" in str(caught.value)

        doc["reason"] = "one text exceeds the 77-token window; recounted from tokenizer output"
        inputs["token_stats"].write_text(json.dumps(doc), encoding="utf-8")
        prep = prepare_p1(**inputs)
        assert prep.token_stats["n_truncated"] == 1
        assert prep.report["token_stats"]["corrected"]["reason"] == doc["reason"]


def test_token_stats_histogram_must_sum_to_the_count():
    with Raises(PrepareError) as caught:
        _prep(stats={"histogram": {str(config.TEXT_CONTEXT_LEN): TRAIN - 1}})
    assert "sums to" in str(caught.value)


def test_token_stats_must_be_a_json_object():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        inputs["token_stats"].write_text("[1, 2, 3]", encoding="utf-8")
        with Raises(PrepareError) as caught:
            prepare_p1(**inputs)
        assert "JSON object" in str(caught.value)


# --------------------------------------------------------------------------- #
# 12. Nothing is written to the inputs; the outputs are self-describing
# --------------------------------------------------------------------------- #
def test_preparation_leaves_every_input_untouched():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        watched = {path: sha256_file(path) for path in inputs.values() if isinstance(path, Path)}
        prep = prepare_p1(**inputs)
        write_preparation(prep, Path(tmp) / "out", inputs=inputs)
        assert watched == {path: sha256_file(path) for path in watched}
        assert prep.report["writes_to_inputs"] is False


def test_output_inside_an_input_directory_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        prep = prepare_p1(**inputs)
        with Raises(PrepareError) as caught:
            write_preparation(prep, Path(tmp), inputs=inputs)
        assert "overlaps" in str(caught.value)


def test_written_plan_pairs_and_report_agree():
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        prep = prepare_p1(**inputs)
        written = write_preparation(prep, Path(tmp) / "out", inputs=inputs)

        plan_doc = json.loads(written["plan"].read_text(encoding="utf-8"))
        assert plan_doc["plan_digest"] == prep.plan.digest
        assert plan_doc["pairs"] == len(prep.pairs)
        assert plan_doc["plan"]["track"] == "P1"
        assert plan_doc["orientation"]["query"].startswith("image embeddings")
        assert plan_doc["namespaces"]["corpus_id_base"] == IMAGE_COUNT

        lines = written["pairs"].read_text(encoding="utf-8").splitlines()
        assert len(lines) == len(prep.pairs)
        first = json.loads(lines[0])
        assert first["query_id"] == prep.query_ids[0]
        assert first["corpus_id"] == prep.corpus_ids[0]
        assert first["filename"] == prep.text_order[0]
        assert first["text_row"] == 0

        report = json.loads(written["report"].read_text(encoding="utf-8"))
        assert report["plan"]["digest"] == prep.plan.digest
        assert report["outputs"]["pairs_sha256"] == sha256_file(written["pairs"])
        assert report["unresolved"] == list(prep.unresolved)


# --------------------------------------------------------------------------- #
# 13. The CLI refuses with exit code 2 and writes nothing
# --------------------------------------------------------------------------- #
def _argv(inputs: dict, out: Path) -> list[str]:
    return [
        "--images", str(inputs["images"]),
        "--records", str(inputs["records_path"]),
        "--image-manifest", str(inputs["image_manifest"]),
        "--annotations", str(inputs["annotations"]),
        "--text-embeddings", str(inputs["text_embeddings"]),
        "--text-manifest", str(inputs["text_manifest"]),
        "--token-stats", str(inputs["token_stats"]),
        "--checkpoint-sha256", CHECKPOINT,
        "--out", str(out),
    ]


def test_cli_refuses_a_bad_digest_with_exit_2_and_writes_nothing():
    from tools.s4_prepare_p1 import main

    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp), image={"digest": "6" * 64})
        out = Path(tmp) / "out"
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            assert main(_argv(inputs, out)) == 2
        assert stderr.getvalue().startswith("REFUSED:")
        assert not out.exists()


def test_cli_refuses_a_short_payload_with_exit_2_and_writes_nothing():
    """The CLI keeps the production expectations, so a toy payload is itself a refusal."""
    from tools.s4_prepare_p1 import main

    with tempfile.TemporaryDirectory() as tmp:
        inputs = _dataset(Path(tmp))
        out = Path(tmp) / "out"
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            assert main(_argv(inputs, out)) == 2
        assert "expected (10000, 1024)" in stderr.getvalue()
        assert not out.exists()
