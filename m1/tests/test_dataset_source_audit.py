"""WP3 — generic dataset source resolution and auditing.

GATE: G-DATASET. Stdlib harness (no pytest). A synthetic file-image/JSON
adapter and the production FairVLMed adapter are audited through the same
spec-driven path (``audit_dataset_sources``): expectations come from
declared capabilities + spec descriptors, evidence from the adapter
protocol. Missing evidence is a named failed check; a non-directory root
and malformed capabilities are refused. The S1 tools
(``tools/audit_dataset.py`` / ``preflight_dataset.py``) are untouched —
they verify the acquired FairVLMed release receipt-side.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from m1.dataset import (
    CAPABILITY_FILE_IMAGES,
    CAPABILITY_JSON_ANNOTATIONS,
    CAPABILITY_SIDECAR_LABELS,
    AnnotationContract,
    ArtifactLayout,
    DatasetError,
    DatasetSpec,
    Discovery,
    EmbeddingSpec,
    EvalEndpoints,
    FairVLMedAdapter,
    ImageSpec,
    LabelSpec,
    LicenseSpec,
    MetadataField,
    MetadataSchema,
    RetrievalConfig,
    SplitResolution,
    SplitSpec,
    audit_dataset_sources,
    validate_capabilities,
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
            aliases={"train": "fit", "test": "holdout"},
            reserved=frozenset(),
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
                    string_codebook={"A": "Alpha"},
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
                string_codebook={"0": "zero", "1": "one"},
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
        ),
        retrieval=RetrievalConfig(similarity="dot", metric="ip", k_store=7),
        eval=EvalEndpoints(
            p1="synthetic paired task",
            p2="synthetic classification task",
            subset_endpoints=(),
            subgroup_keys=(),
            expected_counts={},
        ),
        artifact_hints=ArtifactLayout(
            records="records.json",
            rankings="rankings.jsonl",
            summary="summary.json",
            test_labels="labels.json",
        ),
    )


class _SyntheticFilesAdapter:
    """Minimal protocol adapter over a JSON-annotations/file-images tree."""

    def __init__(self, spec: DatasetSpec, capabilities) -> None:
        self.spec = spec
        self.capabilities = validate_capabilities(capabilities)

    def discover(self, root: Path) -> Discovery:
        path = Path(root)
        return Discovery(
            root=path,
            split_dirs=tuple(sorted(p.name for p in path.iterdir() if p.is_dir())),
            csv_files=tuple(sorted(path.rglob("*.csv"))),
            npz_count=sum(1 for _ in path.rglob("*.npz")),
        )

    def resolve_splits(self, root: Path) -> SplitResolution:
        path = Path(root)
        if not (path / "annotations.json").is_file():
            raise DatasetError("no annotations.json — no split column to resolve (synthetic)")
        return SplitResolution(
            source="data_summary_column",
            detail="annotations.json column 'subset'",
            counts={"fit": 2, "holdout": 1},
            join_column="image_path",
        )

    def annotation_columns(self) -> AnnotationContract:
        return AnnotationContract(
            id_columns=("uid",),
            split_columns=("subset",),
            join_columns=("image_path",),
            label_columns=("grade",),
            text_columns=("note",),
            demographic_columns=("site",),
        )

    def load_records(self, root: Path, *, allow_val: bool = True) -> list:
        return []

    def read_image(self, path: Path) -> object:
        raise NotImplementedError("audit path never reads payloads")

    def read_metadata(self, path: Path) -> object:
        raise NotImplementedError("audit path never reads payloads")

    def read_label(self, path: Path, label: str | None = None) -> object:
        return None

    def read_sidecar_labels(self, path: Path, *, label: str | None = None) -> dict:
        return {}


def _synthetic_adapter() -> _SyntheticFilesAdapter:
    return _SyntheticFilesAdapter(
        _synthetic_files_spec(),
        {CAPABILITY_FILE_IMAGES, CAPABILITY_JSON_ANNOTATIONS, CAPABILITY_SIDECAR_LABELS},
    )


def _tree(root: Path, *, annotations: bool = True, images: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if annotations:
        (root / "annotations.json").write_text(
            json.dumps([{"uid": "a", "subset": "fit"}]), encoding="utf-8"
        )
    if images:
        images_dir = root / "images"
        images_dir.mkdir(exist_ok=True)
        (images_dir / "a.jpg").write_bytes(b"synthetic")
        (images_dir / "b.jpg").write_bytes(b"synthetic")
    return root


def test_audit_accepts_a_complete_synthetic_tree() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = _tree(Path(tmp) / "data")
        audit = audit_dataset_sources(_synthetic_adapter(), root)
        assert audit.ok, audit.as_dict()
        assert audit.dataset_id == "synthetic-files"
        assert audit.split_source == "data_summary_column"
        assert audit.split_counts == {"fit": 2, "holdout": 1}
        assert audit.join_column == "image_path"
        assert audit.json_count == 1
        assert audit.check("split-evidence").status == "present"
        assert audit.check("annotations").status == "present"
        assert audit.check("image-container").status == "present"
        assert "images/*.jpg" in audit.check("image-container").detail
        assert audit.check("label:grade").status == "declared"
        json.dumps(audit.as_dict())  # serialisable report


def test_audit_reports_missing_evidence_without_raising() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # Annotations but no images -> named missing check, ok False.
        root = _tree(Path(tmp) / "no-images", images=False)
        audit = audit_dataset_sources(_synthetic_adapter(), root)
        assert not audit.ok
        assert audit.failed() == ("image-container",)
        assert audit.check("image-container").status == "missing"

        # Images but no annotations -> split evidence refused + annotations missing.
        root = _tree(Path(tmp) / "no-annotations", annotations=False)
        audit = audit_dataset_sources(_synthetic_adapter(), root)
        assert not audit.ok
        assert audit.check("split-evidence").status == "refused"
        assert "annotations" in audit.failed()
        assert audit.split_source is None

    # A root that is not a directory is a caller error: refused, not reported.
    _raises(
        DatasetError,
        lambda: audit_dataset_sources(_synthetic_adapter(), "/nonexistent/synthetic-root"),
        match="not a directory",
    )


def test_audit_refuses_malformed_capabilities() -> None:
    adapter = _synthetic_adapter()
    adapter.capabilities = frozenset({"bogus-capability"})
    with tempfile.TemporaryDirectory() as tmp:
        root = _tree(Path(tmp) / "data")
        _raises(
            ValueError,
            lambda: audit_dataset_sources(adapter, root),
            match="unknown adapter capabilities",
        )


def test_audit_fairvlmed_tree_through_the_generic_path() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "fairvlmed"
        for name in ("Training", "Validation", "Test"):
            (root / name).mkdir(parents=True)
        annotations = root / "annotations"
        annotations.mkdir()
        (annotations / "data_summary.csv").write_text(
            "filename,use,glaucoma\n", encoding="utf-8"
        )
        adapter = FairVLMedAdapter()

        # Complete-enough tree: dummy NPZ names satisfy the container check
        # (the audit counts names; it never opens payloads).
        (root / "Training" / "data_00001.npz").write_bytes(b"")
        audit = audit_dataset_sources(adapter, root)
        assert audit.ok, audit.as_dict()
        assert audit.dataset_id == "fairvlmed"
        assert audit.split_source == "directories"
        assert audit.join_column == "filename"
        assert audit.check("split-directories").status == "present"
        assert audit.check("image-container").status == "present"
        assert audit.npz_count == 1
        assert audit.check("label:glaucoma").status == "declared"

        # Without any NPZ the generic path names the container check failed.
        (root / "Training" / "data_00001.npz").unlink()
        audit = audit_dataset_sources(adapter, root)
        assert not audit.ok
        assert audit.failed() == ("image-container",)
