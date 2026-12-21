"""Stage 6 WP1 — spec v2 and adapter capability contract (additive only).

GATE: G-DATASET. Stdlib harness (no pytest). Synthetic fixtures only: a
deliberately non-FairVLMed spec/adapter is built in memory. Nothing here
registers a production dataset, reads real data, or touches artifacts.

What is proved:

* every Stage 1/2 FairVLMed value is unchanged, including the objects
  ``m1.config`` re-exports and the frozen ``config_digest()`` baseline;
* the new v2 fields state FairVLMed's previously implicit semantics
  (NPZ single-channel image, binary glaucoma label, unit-norm embeddings,
  score-desc/id-asc tie-break, structured P1/P2 task descriptors);
* a synthetic spec can declare different splits, image container, metadata
  types/codebooks, label kind, embedding binding, retrieval profile, and
  tasks — and a synthetic adapter can satisfy the protocol and the known
  capability vocabulary against it;
* legacy-style constructors that omit every v2 field keep working with the
  documented defaults;
* the production registry still holds only FairVLMed (WP1 adds contract,
  not a dataset).
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

from m1 import config
from m1.dataset import (
    CAPABILITY_COLUMN_SPLITS,
    CAPABILITY_FILE_IMAGES,
    CAPABILITY_JSON_ANNOTATIONS,
    CAPABILITY_MULTICLASS_LABELS,
    CAPABILITY_NPZ,
    CAPABILITY_SIDECAR_LABELS,
    CAPABILITY_STRING_LABELS,
    FAIRVLMED,
    REGISTRY,
    SPEC_CONTRACT_VERSION,
    SpecValidationError,
    AnnotationContract,
    ArtifactLayout,
    DatasetAdapter,
    DatasetRegistry,
    DatasetSpec,
    Discovery,
    EmbeddingSpec,
    EvalEndpoints,
    ImageSpec,
    LabelSpec,
    LabelValue,
    LicenseSpec,
    MetadataField,
    MetadataSchema,
    RetrievalConfig,
    SplitResolution,
    SplitSpec,
    TaskSpec,
    validate_capabilities,
    validate_dataset_spec,
)
from m1.dataset.fairvlmed import FAIRVLMED_CAPABILITIES
from m1.experiment.s4_driver import config_digest

GATE = "G-DATASET"

#: The frozen pre-WP1 baseline (pinned in test_dataset_engine_wiring.py).
CONFIG_DIGEST_BASELINE = "0cb14e36198f160f9f2635d1ab7de232510cf2e9e9a4858af783a72255be1e96"


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _synthetic_spec() -> DatasetSpec:
    """A deliberately un-FairVLMed v2 spec: every new field exercised."""
    return DatasetSpec(
        dataset_id="synthetic-x",
        display_name="Synthetic X",
        modality="synthetic radiograph",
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
            shape=(8, 8, 3),
            description="synthetic file image",
            container="file-images",
            decoder="jpeg-file",
            path_pattern="images/*.jpg",
            channels=3,
            channel_order="RGB",
            preview_transform="thumbnail",
        ),
        metadata=MetadataSchema(
            fields=(
                MetadataField(
                    name="site",
                    members=("site",),
                    kind="code",
                    value_type="category",
                    display_label="Site",
                    required=True,
                    string_codebook={"A": "Alpha", "B": "Beta"},
                    subgroup=True,
                ),
                MetadataField(
                    name="score",
                    members=("score",),
                    kind="text",
                    value_type="number",
                    display_label="Score",
                    missing_tokens=("NA", ""),
                    unit="score",
                    minimum=0.0,
                    maximum=1.0,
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
                positive_codes=("2",),
                missing_codes=("missing",),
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
            model_revision="rev-1",
            checkpoint_sha256="a" * 64,
            text_field="note",
        ),
        retrieval=RetrievalConfig(
            similarity="dot",
            metric="ip",
            k_store=7,
            tie_break="score_desc,id_desc",
            similarity_transform="identity",
        ),
        eval=EvalEndpoints(
            p1="synthetic paired task",
            p2="synthetic classification task",
            subset_endpoints=(),
            subgroup_keys=("site",),
            expected_counts={"train_images": 4},
            tasks=(
                TaskSpec(
                    task_id="X1",
                    kind="image_image",
                    description="nearest neighbours in the fit split",
                    query_split="holdout",
                    corpus_split="fit",
                    label_name="grade",
                    metrics=("macro-F1",),
                    claim_scope="synthetic_only",
                ),
                TaskSpec(
                    task_id="X2",
                    kind="paired_image_text",
                    query_split="fit",
                    corpus_split="fit",
                    metrics=("R@1",),
                    claim_scope="synthetic_only",
                    deferred=True,
                ),
            ),
        ),
        artifact_hints=ArtifactLayout(
            records="records.json",
            rankings="rankings.jsonl",
            summary="summary.json",
            test_labels="labels.json",
        ),
        research_notes=("synthetic note",),
    )


class _SyntheticAdapter:
    """Minimal DatasetAdapter against the synthetic spec (contract only)."""

    def __init__(self, spec: DatasetSpec) -> None:
        self.spec = spec
        self.capabilities = validate_capabilities(
            {
                CAPABILITY_FILE_IMAGES,
                CAPABILITY_JSON_ANNOTATIONS,
                CAPABILITY_COLUMN_SPLITS,
                CAPABILITY_SIDECAR_LABELS,
                CAPABILITY_MULTICLASS_LABELS,
                CAPABILITY_STRING_LABELS,
            }
        )

    def discover(self, root: Path) -> Discovery:
        return Discovery(root=root, split_dirs=(), csv_files=(), npz_count=0)

    def resolve_splits(self, root: Path) -> SplitResolution:
        return SplitResolution(
            source="column-splits", detail=f"synthetic root {root}", counts={}
        )

    def annotation_columns(self) -> AnnotationContract:
        return AnnotationContract(
            id_columns=("id",),
            split_columns=("split",),
            join_columns=("filename",),
            label_columns=("grade",),
            text_columns=("note",),
            demographic_columns=("site",),
        )

    def load_records(self, root: Path, *, allow_val: bool = True) -> list:
        return []

    def read_image(self, path: Path) -> object:
        return {"synthetic_image": str(path)}

    def read_metadata(self, path: Path) -> object:
        return {}

    def read_label(self, path: Path, label: str | None = None) -> LabelValue | None:
        spec_label = self.spec.labels[0]
        return LabelValue(
            name=label or spec_label.name,
            code="1",
            meaning=spec_label.string_codebook["1"],
            source="sidecar:grades.json",
        )

    def read_sidecar_labels(
        self, path: Path, *, label: str | None = None
    ) -> dict[str, LabelValue]:
        return {}


# --------------------------------------------------------------------------- #
# FairVLMed: legacy values unchanged, v2 descriptors state the old semantics
# --------------------------------------------------------------------------- #
def test_fairvlmed_legacy_values_and_config_digest_unchanged() -> None:
    spec = FAIRVLMED
    assert config_digest() == CONFIG_DIGEST_BASELINE
    assert config.EXPECTED_COUNTS is spec.eval.expected_counts
    assert config.SPLIT_ALIASES is spec.splits.aliases
    assert config.RESERVED_SPLITS is spec.splits.reserved
    assert config.SUBGROUP_KEYS is spec.eval.subgroup_keys
    assert (config.EMBED_DIM, config.EMBED_DTYPE, config.EMBED_TOL) == (1024, "float32", 1e-5)
    assert (config.TEXT_COUNT, config.TEXT_CONTEXT_LEN) == (7000, 77)
    assert config.SUBSET_713 == spec.eval.subset_endpoints[0] == "report_bridge_713"
    assert spec.image.member == "slo_fundus"
    assert spec.image.shape == (664, 512)
    assert spec.labels[0].codebook == {0: "Non-Glaucoma", 1: "Glaucoma"}
    assert spec.retrieval.k_store == 15
    assert len(spec.eval.expected_counts) == 13
    assert len(spec.research_notes) == 5


def test_fairvlmed_v2_descriptors_match_legacy_semantics() -> None:
    spec = FAIRVLMED
    assert spec.contract_version == SPEC_CONTRACT_VERSION == 2
    assert spec.image.container == "npz"
    assert spec.image.decoder == "npz-member"
    assert spec.image.channels == 1
    assert spec.image.channel_order == "gray"
    # The field flags declare *membership*; ``eval.subgroup_keys`` remains
    # the legacy ordered tuple, so compare as sets (order differs by design).
    assert {f.name for f in spec.metadata.fields if f.subgroup} == set(
        spec.eval.subgroup_keys
    )
    assert spec.metadata.field_by_name("age").value_type == "integer"
    assert spec.metadata.field_by_name("marital_status").subgroup is False
    label = spec.labels[0]
    assert label.kind == "binary"
    assert label.positive_codes == (1,)
    assert label.negative_codes == (0,)
    assert label.applicable_metrics == ("AUROC",)
    assert spec.embedding.normalization == "l2"
    assert spec.embedding.text_field == "gpt4_summary"
    assert spec.retrieval.tie_break == "score_desc,id_asc"
    tasks = {t.task_id: t for t in spec.eval.tasks}
    assert tasks["P1"].kind == "paired_image_text"
    assert tasks["P1"].query_split == tasks["P1"].corpus_split == "training"
    assert tasks["P1"].claim_scope == "frozen_alignment"
    assert tasks["P2"].label_name == "glaucoma"
    assert tasks["P2"].query_split == "test"
    assert tasks["P2"].corpus_split == "training"
    assert tasks["P2"].claim_scope == "knn_confirmatory"
    assert tasks["P2"].metrics == ("AUROC",)


def test_fairvlmed_capabilities_are_known_and_unchanged() -> None:
    expected = frozenset(
        {
            "npz",
            "csv-annotations",
            "split-dirs",
            "split-files",
            "in-npz-labels",
            "sidecar-labels",
        }
    )
    assert FAIRVLMED_CAPABILITIES == expected
    assert validate_capabilities(FAIRVLMED_CAPABILITIES) == expected


def test_production_registry_still_holds_only_fairvlmed() -> None:
    # WP-α2: IU-Xray (annotation-only) joins the registry; FairVLMed
    # remains the only *production* dataset. ids() is sorted.
    assert REGISTRY.ids() == ("fairvlmed", "iu-xray")
    assert REGISTRY.get("fairvlmed") is FAIRVLMED


# --------------------------------------------------------------------------- #
# Legacy constructors: omitting every v2 field keeps working (defaults)
# --------------------------------------------------------------------------- #
def test_legacy_constructors_get_documented_defaults() -> None:
    image = ImageSpec(member="m", dtype="uint8", shape=(1, 1), description="")
    assert (image.container, image.decoder, image.channels, image.channel_order) == (
        "npz",
        "npz-member",
        1,
        "gray",
    )
    field = MetadataField(name="age", members=("age",), kind="age")
    assert (field.value_type, field.required, field.subgroup) == (None, False, False)
    assert field.string_codebook is None
    label = LabelSpec(name="y", sources=(), codebook={0: "no", 1: "yes"}, role="")
    # Compatibility-safe default: a legacy constructor must not silently
    # acquire binary semantics from a two-entry codebook alone.
    assert label.kind == "unspecified"
    assert label.kind != "binary"
    assert label.positive_codes == ()
    assert label.multi_label is False
    embedding = EmbeddingSpec(
        model_id="m",
        display_name="M",
        tokenizer_id="t",
        dim=1,
        dtype="float32",
        precision="FP32",
        tol=0.0,
        context_len=1,
        text_count=1,
    )
    assert embedding.normalization == "l2"
    assert embedding.text_field is None
    retrieval = RetrievalConfig(similarity="cosine", metric="cosine", k_store=1)
    assert retrieval.tie_break == "score_desc,id_asc"
    endpoints = EvalEndpoints(
        p1="",
        p2="",
        subset_endpoints=(),
        subgroup_keys=(),
        expected_counts={},
    )
    assert endpoints.tasks == ()


# --------------------------------------------------------------------------- #
# Synthetic spec/adapter: the contract expresses a non-FairVLMed dataset
# --------------------------------------------------------------------------- #
def test_synthetic_spec_declares_non_fairvlmed_contract() -> None:
    spec = _synthetic_spec()
    assert spec.contract_version == 2
    assert (spec.splits.train, spec.splits.validation, spec.splits.test) == (
        "fit",
        "dev",
        "holdout",
    )
    assert spec.splits.display_names["fit"] == "Fit"
    assert spec.image.container == "file-images"
    assert spec.image.shape == (8, 8, 3)
    assert spec.image.dims == "8 x 8 x 3"
    assert spec.image.channels == 3
    assert spec.image.channel_order == "RGB"
    site = spec.metadata.field_by_name("site")
    assert site.required is True
    assert site.subgroup is True
    assert spec.metadata.string_codebooks()["site"] == {"A": "Alpha", "B": "Beta"}
    assert spec.metadata.field_by_name("score").missing_tokens == ("NA", "")
    _raises(KeyError, lambda: spec.metadata.field_by_name("absent"))
    grade, findings = spec.labels
    assert grade.kind == "multiclass"
    assert grade.string_codebook["2"] == "two"
    assert findings.kind == "multilabel"
    assert findings.multi_label is True
    assert spec.embedding.dim == 8
    assert spec.embedding.normalization == "none"
    assert spec.embedding.text_field == "note"
    assert spec.embedding.checkpoint_sha256 == "a" * 64
    assert spec.retrieval.metric == "ip"
    assert spec.retrieval.tie_break == "score_desc,id_desc"
    assert spec.eval.tasks[0].label_name == "grade"
    assert spec.eval.tasks[1].deferred is True
    registry = DatasetRegistry((spec, FAIRVLMED))
    assert registry.ids() == ("fairvlmed", "synthetic-x")
    assert registry.get("synthetic-x") is spec


def test_synthetic_adapter_satisfies_protocol_and_capabilities() -> None:
    spec = _synthetic_spec()
    adapter = _SyntheticAdapter(spec)
    assert isinstance(adapter, DatasetAdapter)
    # ``capabilities`` is a declared protocol member (annotation), even
    # though runtime isinstance cannot enforce its value contract.
    assert "capabilities" in getattr(DatasetAdapter, "__annotations__", {})
    assert adapter.spec is spec
    assert validate_capabilities(adapter.capabilities) == adapter.capabilities
    root = Path("/synthetic-root")
    assert adapter.discover(root).root == root
    assert adapter.resolve_splits(root).source == "column-splits"
    contract = adapter.annotation_columns()
    assert contract.label_columns == ("grade",)
    assert contract.text_columns == ("note",)
    assert adapter.load_records(root) == []
    assert adapter.read_image(Path("x.jpg")) == {"synthetic_image": "x.jpg"}
    label = adapter.read_label(Path("x.jpg"))
    assert label is not None
    assert (label.code, label.meaning) == ("1", "one")


def test_capability_validation_refuses_unknown_and_empty() -> None:
    _raises(ValueError, lambda: validate_capabilities(set()), match="non-empty")
    _raises(
        ValueError,
        lambda: validate_capabilities({CAPABILITY_NPZ, "made-up"}),
        match="unknown adapter capabilities",
    )
    _raises(
        ValueError,
        lambda: validate_capabilities({CAPABILITY_NPZ, " "}),
        match="malformed",
    )
    # Non-string / unhashable / bare-string inputs are refused as ValueError,
    # never as an incidental TypeError from set/sort operations.
    for bad in (
        [CAPABILITY_NPZ, 123],
        [CAPABILITY_NPZ, None],
        [["npz"]],
        "npz",
        b"npz",
        None,
    ):
        _raises(
            ValueError,
            lambda bad=bad: validate_capabilities(bad),
            match="malformed",
        )


def test_v2_dataclasses_are_still_frozen() -> None:
    spec = _synthetic_spec()
    _raises(FrozenInstanceError, lambda: setattr(spec.image, "channels", 1))
    _raises(FrozenInstanceError, lambda: setattr(spec.labels[0], "kind", "binary"))
    _raises(FrozenInstanceError, lambda: setattr(spec.eval.tasks[0], "deferred", True))
    _raises(FrozenInstanceError, lambda: setattr(spec, "contract_version", 1))


# --------------------------------------------------------------------------- #
# WP1 review hardening: shape generality + explicit validation
# --------------------------------------------------------------------------- #
def test_image_shape_representations() -> None:
    gray = ImageSpec(member="m", dtype="uint8", shape=(664, 512), description="")
    assert gray.shape == (664, 512)
    assert gray.dims == "664 x 512"
    rgb = ImageSpec(
        member="pixels",
        dtype="uint8",
        shape=(8, 8, 3),
        description="synthetic RGB",
        container="file-images",
        decoder="jpeg-file",
        channels=3,
        channel_order="RGB",
    )
    assert rgb.dims == "8 x 8 x 3"
    variable = ImageSpec(
        member="pixels",
        dtype="uint8",
        shape=None,
        description="synthetic variable-size files",
        container="file-images",
        decoder="jpeg-file",
        path_pattern="images/*.jpg",
        channels=3,
        channel_order="RGB",
    )
    assert variable.shape is None
    assert variable.dims == "variable"
    base = _synthetic_spec()
    unspecified = replace(base, image=replace(base.image, shape=None))
    assert unspecified.image.dims == "variable"
    assert validate_dataset_spec(unspecified) is unspecified


def test_validate_dataset_spec_accepts_explicit_v2_specs() -> None:
    assert validate_dataset_spec(FAIRVLMED) is FAIRVLMED
    spec = _synthetic_spec()
    assert validate_dataset_spec(spec) is spec


def test_validate_dataset_spec_refuses_malformed_declarations() -> None:
    label = FAIRVLMED.labels[0]
    gender = FAIRVLMED.metadata.fields[1]
    cases = [
        (
            "legacy/unspecified label kind",
            replace(FAIRVLMED, labels=(replace(label, kind="unspecified"),)),
            "must declare its label kind",
        ),
        (
            "unsupported channel count",
            replace(FAIRVLMED, image=replace(FAIRVLMED.image, channels=5)),
            "supported channel count",
        ),
        (
            "3-channel declaration with 2-D shape",
            replace(
                FAIRVLMED,
                image=replace(
                    FAIRVLMED.image, shape=(664, 512), channels=3, channel_order="RGB"
                ),
            ),
            "channel-last",
        ),
        (
            "unsupported metadata value type",
            replace(
                FAIRVLMED,
                metadata=replace(
                    FAIRVLMED.metadata,
                    fields=(replace(FAIRVLMED.metadata.fields[0], value_type="bogus"),)
                    + FAIRVLMED.metadata.fields[1:],
                ),
            ),
            "value_type",
        ),
        (
            "inverted metadata range",
            replace(
                FAIRVLMED,
                metadata=replace(
                    FAIRVLMED.metadata,
                    fields=(FAIRVLMED.metadata.fields[0], replace(gender, minimum=2.0, maximum=1.0))
                    + FAIRVLMED.metadata.fields[2:],
                ),
            ),
            "range is inverted",
        ),
        (
            "positive/negative code overlap",
            replace(FAIRVLMED, labels=(replace(label, positive_codes=(0,)),)),
            "codes overlap",
        ),
        (
            "positive code absent from codebook",
            replace(FAIRVLMED, labels=(replace(label, positive_codes=(99,)),)),
            "absent from the declared codebook",
        ),
        (
            "non-positive embedding dimension",
            replace(FAIRVLMED, embedding=replace(FAIRVLMED.embedding, dim=0)),
            "embedding.dim",
        ),
        (
            "unsupported embedding normalization",
            replace(FAIRVLMED, embedding=replace(FAIRVLMED.embedding, normalization="bogus")),
            "embedding.normalization",
        ),
        (
            "unsupported retrieval metric",
            replace(FAIRVLMED, retrieval=replace(FAIRVLMED.retrieval, metric="euclidean")),
            "retrieval.metric",
        ),
        (
            "unsupported tie-break",
            replace(FAIRVLMED, retrieval=replace(FAIRVLMED.retrieval, tie_break="score asc")),
            "retrieval.tie_break",
        ),
        (
            "task split reference is not canonical",
            replace(
                FAIRVLMED,
                eval=replace(
                    FAIRVLMED.eval,
                    tasks=(replace(FAIRVLMED.eval.tasks[0], query_split="nope"), FAIRVLMED.eval.tasks[1]),
                ),
            ),
            "query_split",
        ),
        (
            "duplicate task id",
            replace(
                FAIRVLMED,
                eval=replace(
                    FAIRVLMED.eval,
                    tasks=(FAIRVLMED.eval.tasks[0], replace(FAIRVLMED.eval.tasks[1], task_id="P1")),
                ),
            ),
            "duplicate task_id",
        ),
    ]
    for name, bad_spec, match in cases:
        _raises(
            SpecValidationError,
            lambda bad_spec=bad_spec: validate_dataset_spec(bad_spec),
            match=match,
        )


# --------------------------------------------------------------------------- #
# WP1 final hardening: malformed field types, overflow, alias shadowing
# --------------------------------------------------------------------------- #
def test_validate_dataset_spec_refuses_malformed_field_types() -> None:
    """Unhashable/non-string field values must surface as SpecValidationError.

    Regression: membership tests against vocabularies/sets used to leak a
    bare ``TypeError: unhashable type`` (e.g. list values) before the
    supported-value check could report a spec problem.
    """
    spec = _synthetic_spec()
    field0 = spec.metadata.fields[0]
    task0 = spec.eval.tasks[0]
    cases = [
        (
            "unhashable image.channel_order",
            replace(spec, image=replace(spec.image, channel_order=["RGB"])),
            "image.channel_order must be a string",
        ),
        (
            "unhashable metadata kind",
            replace(
                spec,
                metadata=replace(
                    spec.metadata,
                    fields=(replace(field0, kind=["code"]),) + spec.metadata.fields[1:],
                ),
            ),
            "kind must be a string",
        ),
        (
            "unhashable metadata value_type",
            replace(
                spec,
                metadata=replace(
                    spec.metadata,
                    fields=(replace(field0, value_type=["category"]),)
                    + spec.metadata.fields[1:],
                ),
            ),
            "value_type must be a string",
        ),
        (
            "unhashable label kind",
            replace(spec, labels=(replace(spec.labels[0], kind=["multiclass"]), spec.labels[1])),
            "kind must be a string",
        ),
        (
            "unhashable embedding normalization",
            replace(spec, embedding=replace(spec.embedding, normalization=["none"])),
            "embedding.normalization must be a string",
        ),
        (
            "unhashable retrieval similarity",
            replace(spec, retrieval=replace(spec.retrieval, similarity=["dot"])),
            "retrieval.similarity must be a string",
        ),
        (
            "unhashable retrieval metric",
            replace(spec, retrieval=replace(spec.retrieval, metric=["ip"])),
            "retrieval.metric must be a string",
        ),
        (
            "unhashable retrieval tie_break",
            replace(spec, retrieval=replace(spec.retrieval, tie_break=["by_score"])),
            "retrieval.tie_break must be a string",
        ),
        (
            "unhashable task kind",
            replace(
                spec,
                eval=replace(
                    spec.eval,
                    tasks=(replace(task0, kind=["image_image"]),) + spec.eval.tasks[1:],
                ),
            ),
            "kind must be a string",
        ),
        (
            "unhashable task label_name (set membership)",
            replace(
                spec,
                eval=replace(
                    spec.eval,
                    tasks=(replace(task0, label_name=["grade"]),) + spec.eval.tasks[1:],
                ),
            ),
            "label_name must be a string",
        ),
        (
            "unhashable task query_split",
            replace(
                spec,
                eval=replace(
                    spec.eval,
                    tasks=(replace(task0, query_split=["holdout"]),) + spec.eval.tasks[1:],
                ),
            ),
            "query_split must be a string",
        ),
        (
            "non-string split alias target",
            replace(spec, splits=replace(spec.splits, aliases={"training": ["fit"]})),
            "must be a string",
        ),
    ]
    for _name, bad_spec, match in cases:
        _raises(
            SpecValidationError,
            lambda bad_spec=bad_spec: validate_dataset_spec(bad_spec),
            match=match,
        )


def test_validate_dataset_spec_refuses_overflow_numbers() -> None:
    """Huge ints must not leak OverflowError from float() conversion."""
    spec = _synthetic_spec()
    score = spec.metadata.fields[1]
    cases = [
        (
            "embedding tol overflow",
            replace(spec, embedding=replace(spec.embedding, tol=10**400)),
            "embedding.tol must be a finite non-negative number",
        ),
        (
            "metadata minimum overflow",
            replace(
                spec,
                metadata=replace(
                    spec.metadata,
                    fields=(spec.metadata.fields[0], replace(score, minimum=10**400)),
                ),
            ),
            "minimum must be a finite",
        ),
    ]
    for _name, bad_spec, match in cases:
        _raises(
            SpecValidationError,
            lambda bad_spec=bad_spec: validate_dataset_spec(bad_spec),
            match=match,
        )


def test_split_aliases_may_restate_canonical_but_not_shadow() -> None:
    """Canonical names may be restated (alias == target); shadowing refuses."""
    spec = _synthetic_spec()
    restated = replace(
        spec,
        splits=replace(
            spec.splits,
            aliases={"fit": "fit", "dev": "dev", "holdout": "holdout", "training": "fit"},
        ),
    )
    assert validate_dataset_spec(restated) is restated
    for alias, target in (("fit", "holdout"), ("holdout", "fit"), ("dev", "fit")):
        shadowed = replace(spec, splits=replace(spec.splits, aliases={alias: target}))
        _raises(
            SpecValidationError,
            lambda shadowed=shadowed: validate_dataset_spec(shadowed),
            match="shadows canonical split",
        )


def test_variable_shape_still_requires_channel_layout() -> None:
    """shape=None varies spatial dims; channels/channel_order stay validated."""
    spec = _synthetic_spec()
    variable = replace(spec, image=replace(spec.image, shape=None))
    assert validate_dataset_spec(variable) is variable
    cases = [
        (
            "variable shape with incompatible channel order",
            replace(
                spec,
                image=replace(spec.image, shape=None, channels=3, channel_order="gray"),
            ),
            "incompatible",
        ),
        (
            "variable shape with unhashable channel order",
            replace(spec, image=replace(spec.image, shape=None, channel_order=["RGB"])),
            "image.channel_order must be a string",
        ),
        (
            "variable shape with unsupported channel count",
            replace(spec, image=replace(spec.image, shape=None, channels=5)),
            "supported channel count",
        ),
    ]
    for _name, bad_spec, match in cases:
        _raises(
            SpecValidationError,
            lambda bad_spec=bad_spec: validate_dataset_spec(bad_spec),
            match=match,
        )
