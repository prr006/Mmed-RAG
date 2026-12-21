"""WP5 — embedding/retrieval compatibility around WP1 specs + WP2 records.

GATE: G-DATASET. Stdlib harness (no pytest). A synthetic dot/ip binding is
compatible; incoherences (cosine over unnormalized rows, too-shallow
k_store for a declared R@10, paired task without a text field, malformed
numbers, incompatible similarity/metric pairs) are reported by name.
FairVLMed's binding is the compatibility evidence for the legacy path:
zero violations, settings and binding description unchanged.
"""

from __future__ import annotations

from dataclasses import replace

from m1.dataset import (
    FAIRVLMED,
    ArtifactLayout,
    CanonicalRecord,
    CompatibilityError,
    DatasetSpec,
    EmbeddingSpec,
    EvalEndpoints,
    ImageSpec,
    LabelSpec,
    LicenseSpec,
    MetadataField,
    MetadataSchema,
    RetrievalConfig,
    SplitSpec,
    TaskSpec,
    canonicalize_record,
    describe_binding,
    require_compatible,
    validate_embedding_retrieval_compatibility,
    validate_records_against_spec,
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


def _synthetic_spec() -> DatasetSpec:
    return DatasetSpec(
        dataset_id="synthetic-files",
        display_name="Synthetic Files",
        modality="synthetic radiograph file",
        license=LicenseSpec(
            name="CC0-1.0", url="https://example.invalid", terms="test fixture"
        ),
        splits=SplitSpec(
            train="fit", validation="dev", test="holdout",
            aliases={"fit": "fit", "train": "fit", "dev": "dev",
                     "holdout": "holdout", "test": "holdout"},
            reserved=frozenset()
        ),
        image=ImageSpec(
            member="pixels", dtype="uint8", shape=None,
            description="synthetic files", container="file-images",
            decoder="jpeg-file", path_pattern="images/*.jpg",
            channels=3, channel_order="RGB",
        ),
        metadata=MetadataSchema(
            fields=(
                MetadataField(
                    name="site", members=("site_code",), kind="code",
                    value_type="category",
                    string_codebook={"A": "Alpha", "B": "Beta"},
                ),
            ),
            age_min=0, age_max=120, codebook_source="synthetic fixture",
        ),
        labels=(
            LabelSpec(
                name="grade", sources=("sidecar:grades.json",), codebook={},
                role="synthetic multiclass target", kind="multiclass",
                string_codebook={"0": "zero", "1": "one", "2": "two"},
            ),
        ),
        embedding=EmbeddingSpec(
            model_id="toy-model", display_name="Toy-Model",
            tokenizer_id="toy-tokenizer", dim=8, dtype="float32",
            precision="FP32", tol=1e-3, context_len=16, text_count=4,
            normalization="l2", preprocessing_profile="toy-resize-224",
            text_field="note",
        ),
        retrieval=RetrievalConfig(
            similarity="dot", metric="ip", k_store=10,
            tie_break="score_desc,id_asc",
        ),
        eval=EvalEndpoints(
            p1="synthetic paired task", p2="synthetic classification task",
            subset_endpoints=(), subgroup_keys=("site",), expected_counts={},
            tasks=(
                TaskSpec(
                    task_id="X1", kind="paired_image_text",
                    query_split="fit", corpus_split="fit",
                    metrics=("R@1", "R@10"),
                ),
                TaskSpec(
                    task_id="X2", kind="label_transfer",
                    query_split="holdout", corpus_split="fit",
                    label_name="grade", metrics=("macro-F1",),
                ),
            ),
        ),
        artifact_hints=ArtifactLayout(
            records="records.json", rankings="rankings.jsonl",
            summary="summary.json", test_labels="labels.json",
        ),
    )


def test_fairvlmed_binding_is_compatible_and_unchanged() -> None:
    assert validate_embedding_retrieval_compatibility(FAIRVLMED) == ()
    settings = require_compatible(FAIRVLMED)
    assert settings.similarity == "cosine"
    assert settings.metric == "cosine"
    assert settings.tie_break == "score_desc,id_asc"
    assert settings.k_store == 15
    assert settings.similarity_transform is None

    binding = describe_binding(FAIRVLMED)
    assert binding["dataset_id"] == "fairvlmed"
    assert binding["embedding"]["model_id"] == "RN50-CC12M"
    assert binding["embedding"]["dim"] == 1024
    assert binding["embedding"]["normalization"] == "l2"
    assert binding["embedding"]["text_field"] == "gpt4_summary"
    assert binding["retrieval"] == {
        "similarity": "cosine", "metric": "cosine",
        "tie_break": "score_desc,id_asc", "k_store": 15,
        "similarity_transform": None,
    }


def test_synthetic_binding_is_compatible() -> None:
    spec = _synthetic_spec()
    assert validate_embedding_retrieval_compatibility(spec) == ()
    settings = require_compatible(spec)
    assert (settings.similarity, settings.metric, settings.k_store) == ("dot", "ip", 10)


def test_incoherent_bindings_are_reported_by_name() -> None:
    spec = _synthetic_spec()
    cases = [
        (
            "cosine metric over unnormalized rows",
            replace(
                spec,
                embedding=replace(spec.embedding, normalization="none"),
                retrieval=replace(spec.retrieval, similarity="cosine", metric="cosine"),
            ),
            "cosine ranking assumes unit-norm",
        ),
        (
            "incompatible similarity/metric pair",
            replace(spec, retrieval=replace(spec.retrieval, similarity="cosine")),
            "is incompatible",
        ),
        (
            "stored depth shallower than declared R@10",
            replace(spec, retrieval=replace(spec.retrieval, k_store=5)),
            "R@10",
        ),
        (
            "paired task without a text field",
            replace(spec, embedding=replace(spec.embedding, text_field=None)),
            "text_field",
        ),
        (
            "non-positive dim",
            replace(spec, embedding=replace(spec.embedding, dim=0)),
            "embedding.dim",
        ),
        (
            "bool dim is not an int",
            replace(spec, embedding=replace(spec.embedding, dim=True)),
            "embedding.dim",
        ),
        (
            "infinite tol",
            replace(spec, embedding=replace(spec.embedding, tol=float("inf"))),
            "embedding.tol",
        ),
        (
            "overflowing tol int",
            replace(spec, embedding=replace(spec.embedding, tol=10**400)),
            "embedding.tol",
        ),
        (
            "negative tol",
            replace(spec, embedding=replace(spec.embedding, tol=-1e-3)),
            "embedding.tol",
        ),
    ]
    for _name, bad_spec, match in cases:
        violations = validate_embedding_retrieval_compatibility(bad_spec)
        assert any(match in v for v in violations), (match, violations)
        exc = _raises(
            CompatibilityError,
            lambda bad_spec=bad_spec: require_compatible(bad_spec),
        )
        assert exc.violations == violations


def test_records_validated_against_spec() -> None:
    spec = _synthetic_spec()
    good = canonicalize_record(
        spec,
        record_id="img-1",
        split="fit",
        metadata={"site": "A"},
        labels={"grade": "2"},
    )
    assert validate_records_against_spec(spec, [good]) == ()

    wrong_dataset = replace(good, dataset_id="someone-else")
    violations = validate_records_against_spec(spec, [wrong_dataset])
    assert any("dataset_id" in v for v in violations)

    wrong_split = replace(good, split="training")  # FairVLMed spelling, not this spec's
    violations = validate_records_against_spec(spec, [wrong_split])
    assert any("split" in v for v in violations)

    assert validate_records_against_spec(spec, []) != ()

    foreign = CanonicalRecord(
        dataset_id=spec.dataset_id, record_id="img-2", split="fit"
    )
    violations = validate_records_against_spec(spec, [foreign])
    assert any("metadata fields" in v for v in violations)
