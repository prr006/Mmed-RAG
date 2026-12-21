"""WP2 — canonical dataset-independent records (spec-driven, additive).

GATE: G-DATASET. Stdlib harness (no pytest). A synthetic second dataset —
file images, JSON-style annotation rows, column splits, string multiclass
labels, typed metadata — is canonicalised through a WP1 spec + column
contract with no FairVLMed vocabulary anywhere. The FairVLMed bridge is
pinned against legacy ``ImageRecord`` rows and a synthetic
``data_summary.csv`` tree: same rows in, spec-vocabulary records out, and
the legacy loader path itself is untouched.
"""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

from m1.data.schema import ImageRecord
from m1.dataset import (
    FAIRVLMED,
    AnnotationContract,
    ArtifactLayout,
    CanonicalRecordError,
    DatasetSpec,
    EmbeddingSpec,
    EvalEndpoints,
    FairVLMedAdapter,
    ImageSpec,
    LabelSpec,
    LicenseSpec,
    MetadataField,
    MetadataSchema,
    RetrievalConfig,
    SplitSpec,
    canonical_record_from_image_record,
    canonical_split_name,
    canonicalize_record,
    canonicalize_rows,
    decode_label_value,
    decode_metadata_value,
    validate_dataset_spec,
)

GATE = "G-DATASET"


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _synthetic_files_spec() -> DatasetSpec:
    """A second dataset shape: file images + JSON rows + string labels."""
    return DatasetSpec(
        dataset_id="synthetic-files",
        display_name="Synthetic Files",
        modality="synthetic radiograph file",
        license=LicenseSpec(
            name="CC0-1.0", url="https://example.invalid", terms="test fixture"
        ),
        splits=SplitSpec(
            train="fit",
            validation="dev",
            test="holdout",
            aliases={
                "fit": "fit",
                "training": "fit",
                "train": "fit",
                "dev": "dev",
                "holdout": "holdout",
                "test": "holdout",
            },
            reserved=frozenset(),
            display_names={"fit": "Fit", "dev": "Dev", "holdout": "Holdout"},
        ),
        image=ImageSpec(
            member="pixels",
            dtype="uint8",
            shape=None,
            description="variable-size JPEG files",
            container="file-images",
            decoder="jpeg-file",
            path_pattern="images/*.jpg",
            channels=3,
            channel_order="RGB",
        ),
        metadata=MetadataSchema(
            fields=(
                MetadataField(
                    name="site",
                    members=("site_code",),
                    kind="code",
                    value_type="category",
                    string_codebook={"A": "Alpha", "B": "Beta"},
                    display_label="Site",
                    subgroup=True,
                ),
                MetadataField(
                    name="age_years",
                    members=("age",),
                    kind="age",
                    value_type="integer",
                    missing_tokens=("NA", ""),
                    display_label="Age",
                ),
                MetadataField(
                    name="score",
                    members=("score",),
                    kind="text",
                    value_type="number",
                    missing_tokens=("?",),
                    minimum=0.0,
                    maximum=1.0,
                    unit="score",
                ),
                MetadataField(
                    name="verified",
                    members=("verified",),
                    kind="text",
                    value_type="boolean",
                ),
            ),
            age_min=0,
            age_max=120,
            codebook_source="synthetic fixture",
        ),
        labels=(
            LabelSpec(
                name="grade",
                sources=("sidecar:grades.json",),
                codebook={},
                role="synthetic multiclass target",
                kind="multiclass",
                display_name="Grade",
                string_codebook={"0": "zero", "1": "one", "2": "two"},
                applicable_metrics=("macro-F1",),
            ),
            LabelSpec(
                name="findings",
                sources=("sidecar:findings.json",),
                codebook={},
                role="synthetic multilabel target",
                kind="multilabel",
                multi_label=True,
                string_codebook={"present": "present", "absent": "absent"},
            ),
        ),
        embedding=EmbeddingSpec(
            model_id="toy-model",
            display_name="Toy-Model",
            tokenizer_id="toy-tokenizer",
            dim=8,
            dtype="float32",
            precision="FP32",
            tol=1e-3,
            context_len=16,
            text_count=4,
            normalization="none",
            preprocessing_profile="toy-resize-224",
        ),
        retrieval=RetrievalConfig(
            similarity="dot", metric="ip", k_store=7, tie_break="score_desc,id_desc"
        ),
        eval=EvalEndpoints(
            p1="synthetic paired task",
            p2="synthetic classification task",
            subset_endpoints=(),
            subgroup_keys=("site",),
            expected_counts={"train_images": 4},
        ),
        artifact_hints=ArtifactLayout(
            records="records.json",
            rankings="rankings.jsonl",
            summary="summary.json",
            test_labels="labels.json",
        ),
        research_notes=("synthetic note",),
    )


def _contract() -> AnnotationContract:
    return AnnotationContract(
        id_columns=("uid",),
        split_columns=("subset",),
        join_columns=("image_path",),
        label_columns=("grade", "findings"),
        text_columns=("note",),
        demographic_columns=("site",),
    )


def test_synthetic_rows_canonicalise_through_spec_and_contract() -> None:
    spec = _synthetic_files_spec()
    assert validate_dataset_spec(spec) is spec
    rows = [
        {
            "uid": "img-001",
            "subset": "Train",
            "image_path": "images/a.jpg",
            "site_code": "A",
            "age": "42",
            "score": "0.75",
            "verified": "yes",
            "grade": "2",
            "note": "synthetic note",
        },
        {
            "uid": 7,
            "subset": "holdout",
            "image_path": "images/b.jpg",
            "site_code": "Z",          # undocumented code — preserved, never guessed
            "age": "NA",               # declared missing token
            "score": "?",
            "verified": "false",
            "findings": "present",
            # no grade, no note
        },
    ]
    records = canonicalize_rows(spec, rows, _contract())
    assert len(records) == 2

    first = records[0]
    assert first.dataset_id == "synthetic-files"
    assert first.record_id == "img-001"
    assert first.split == "fit"                       # alias "Train" → canonical
    assert first.image_ref == "images/a.jpg"          # join column
    assert first.metadata_value("site") == "Alpha"    # string codebook decode
    assert first.metadata["site"].raw == "A"
    assert first.metadata_value("age_years") == 42
    assert isinstance(first.metadata_value("age_years"), int)
    assert first.metadata_value("score") == 0.75
    assert first.metadata_value("verified") is True
    grade = first.label("grade")
    assert grade is not None and grade.code == "2" and grade.meaning == "two"
    assert grade.source == "annotation"
    assert first.texts == {"note": "synthetic note"}
    assert first.label("findings") is None

    second = records[1]
    assert second.record_id == "7"
    assert second.split == "holdout"
    assert second.metadata_value("site") == "Z"       # verbatim, not guessed
    assert second.metadata["site"].raw == "Z"
    assert second.metadata_value("age_years") is None  # missing token
    assert second.metadata["age_years"].raw == "NA"
    assert second.metadata_value("score") is None
    assert second.metadata_value("verified") is False
    assert second.label("grade") is None              # unlabelled stays unlabelled
    findings = second.label("findings")
    assert findings is not None and findings.code == "present"
    assert second.texts == {}

    # Uniform metadata width: every declared field present on every record.
    assert set(second.metadata) == {"site", "age_years", "score", "verified"}
    json.dumps(first.to_dict())  # JSON-friendly plain dict


def test_canonicalisation_refuses_what_it_cannot_place() -> None:
    spec = _synthetic_files_spec()
    contract = _contract()
    _raises(
        CanonicalRecordError,
        lambda: canonicalize_rows(spec, [{"subset": "fit"}], contract),
        match="no id",
    )
    _raises(
        CanonicalRecordError,
        lambda: canonicalize_rows(spec, [{"uid": "x"}], contract),
        match="no split",
    )
    _raises(
        CanonicalRecordError,
        lambda: canonicalize_rows(
            spec, [{"uid": "x", "subset": "sideways"}], contract
        ),
        match="unknown split",
    )
    _raises(
        CanonicalRecordError,
        lambda: canonicalize_record(
            spec, record_id="x", split="fit", metadata={"ward": "A"}
        ),
        match="undeclared metadata",
    )
    _raises(
        CanonicalRecordError,
        lambda: canonicalize_record(
            spec, record_id="x", split="fit", labels={"outcome": "1"}
        ),
        match="undeclared label",
    )
    _raises(
        CanonicalRecordError,
        lambda: canonicalize_record(spec, record_id="  ", split="fit"),
        match="record id",
    )


def test_metadata_and_label_decoding_rules() -> None:
    spec = _synthetic_files_spec()
    by_name = {f.name: f for f in spec.metadata.fields}
    # Typed coercion refusals — malformed values are refused, never coerced.
    _raises(
        CanonicalRecordError,
        lambda: decode_metadata_value(by_name["age_years"], "abc"),
        match="not an integer",
    )
    _raises(
        CanonicalRecordError,
        lambda: decode_metadata_value(by_name["age_years"], 4.5),
        match="non-integral",
    )
    _raises(
        CanonicalRecordError,
        lambda: decode_metadata_value(by_name["verified"], "maybe"),
        match="boolean",
    )
    assert decode_metadata_value(by_name["age_years"], 42.0).value == 42
    assert decode_metadata_value(by_name["score"], 1).value == 1.0
    assert decode_metadata_value(by_name["verified"], 0).value is False
    # Missing: None, absent-equivalent blank token, declared token.
    assert decode_metadata_value(by_name["age_years"], None).value is None
    assert decode_metadata_value(by_name["age_years"], "").value is None

    # FairVLMed integer codebook through the generic decoder.
    gender = FAIRVLMED.metadata.field_by_name("gender")
    assert decode_metadata_value(gender, 1).value == "Male"
    assert decode_metadata_value(gender, "0").value == "Female"
    undocumented = decode_metadata_value(gender, 9)
    assert undocumented.value == 9 and undocumented.raw == 9  # verbatim

    # Labels: meaning only from verified codebooks; code stays verbatim.
    grade_spec = spec.labels[0]
    decoded = decode_label_value(grade_spec, "2", source="sidecar:grades.json")
    assert decoded is not None and decoded.meaning == "two" and decoded.code == "2"
    unknown = decode_label_value(grade_spec, "9", source="sidecar:grades.json")
    assert unknown is not None and unknown.meaning is None and unknown.code == "9"
    assert decode_label_value(grade_spec, None, source="sidecar:grades.json") is None
    _raises(
        CanonicalRecordError,
        lambda: decode_label_value(grade_spec, True, source="x"),
        match="boolean",
    )


def test_canonical_split_name_is_spec_driven() -> None:
    spec = _synthetic_files_spec()
    assert canonical_split_name(spec, "fit") == "fit"
    assert canonical_split_name(spec, " TRAIN ") == "fit"
    assert canonical_split_name(spec, "Holdout") == "holdout"
    assert canonical_split_name(FAIRVLMED, "Val") == "validation"
    assert canonical_split_name(FAIRVLMED, "training") == "training"
    _raises(
        CanonicalRecordError,
        lambda: canonical_split_name(spec, "sideways"),
        match="unknown split",
    )
    _raises(
        CanonicalRecordError,
        lambda: canonical_split_name(spec, 3),
        match="non-empty string",
    )


def test_fairvlmed_bridge_from_image_records() -> None:
    labelled = ImageRecord(
        item_id=5,
        raw_id="data_00005.npz",
        split="training",
        glaucoma=1,
        race="White",
        gender="Female",
        ethnicity=None,
        language="English",
    )
    record = canonical_record_from_image_record(labelled)
    assert record.dataset_id == "fairvlmed"
    assert record.record_id == "5"
    assert record.split == "training"
    assert record.image_ref is None  # legacy loader retains no filename (documented)
    glaucoma = record.label("glaucoma")
    assert glaucoma is not None
    assert glaucoma.code == 1 and glaucoma.meaning == "Glaucoma"
    assert glaucoma.source == "annotation:data_summary.csv"
    assert record.metadata_value("gender") == "Female"   # verbatim string preserved
    assert record.metadata_value("race") == "White"
    assert record.metadata_value("ethnicity") is None    # absent, not "Unknown"
    assert record.metadata_value("age") is None          # not retained by legacy loader
    assert record.metadata_value("marital_status") is None
    assert set(record.metadata) == {
        "age", "gender", "race", "ethnicity", "language", "marital_status",
    }

    unlabelled = canonical_record_from_image_record(
        ImageRecord(item_id=6, raw_id="x", split="test", glaucoma=None)
    )
    assert unlabelled.label("glaucoma") is None
    assert unlabelled.metadata_value("gender") is None


def test_fairvlmed_adapter_loads_canonical_records() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("Training", "Validation", "Test"):
            (root / name).mkdir()
        annotation_dir = root / "annotations"
        annotation_dir.mkdir()
        header = ["filename", "use", "glaucoma", "gender", "race", "ethnicity", "language"]
        rows = [
            ["data_00001.npz", "Training", "yes", "Male", "Asian", "non-Hispanic", "English"],
            ["data_00002.npz", "Test", "no", "Female", "White", "Hispanic", "Spanish"],
        ]
        with (annotation_dir / "data_summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

        adapter = FairVLMedAdapter()
        records = adapter.load_canonical_records(root)
        assert [r.split for r in records] == ["training", "test"]
        assert records[0].label("glaucoma") is not None
        assert records[0].label("glaucoma").meaning == "Glaucoma"
        assert records[1].label("glaucoma").meaning == "Non-Glaucoma"
        assert records[0].metadata_value("gender") == "Male"
        assert all(r.dataset_id == "fairvlmed" for r in records)
