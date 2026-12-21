"""Phase 2 dataset abstraction (Stages 1–2: spec, registry, adapter).

Dependency direction: ``m1.config`` → ``m1.dataset`` → stdlib + ``m1.data``
(readers delegated to, never modified). Nothing in this package imports
:mod:`m1.config` at module level, :mod:`app` at all (D21 — the two
application decode seams arrive by injection), or any
embedding/retrieval/evaluation implementation.
"""

from __future__ import annotations

from m1.dataset.adapter import (
    CAPABILITY_COLUMN_LABELS,
    CAPABILITY_COLUMN_SPLITS,
    CAPABILITY_CSV_ANNOTATIONS,
    CAPABILITY_FILE_IMAGES,
    CAPABILITY_IMAGE_IMAGE_RETRIEVAL,
    CAPABILITY_IN_NPZ_LABELS,
    CAPABILITY_JSON_ANNOTATIONS,
    CAPABILITY_LABEL_TRANSFER,
    CAPABILITY_MULTICLASS_LABELS,
    CAPABILITY_MULTILABEL_LABELS,
    CAPABILITY_NPZ,
    CAPABILITY_PAIRED_IMAGE_TEXT,
    CAPABILITY_SIDECAR_LABELS,
    CAPABILITY_SPLIT_DIRS,
    CAPABILITY_SPLIT_FILES,
    CAPABILITY_STRING_LABELS,
    KNOWN_CAPABILITIES,
    AnnotationContract,
    DatasetAdapter,
    Discovery,
    ImageReader,
    LabelValue,
    MetadataDecoder,
    SplitResolution,
    validate_capabilities,
)
from m1.dataset.compatibility import (
    CompatibilityError,
    RetrievalSettings,
    describe_binding,
    require_compatible,
    validate_embedding_retrieval_compatibility,
    validate_records_against_spec,
)
from m1.dataset.fairvlmed import (
    FAIRVLMED,
    FairVLMedAdapter,
    canonical_record_from_image_record,
)
from m1.dataset.iuxray import (
    IU_XRAY,
    IU_XRAY_CAPABILITIES,
    IUxrayAdapter,
    IUxrayAlignmentRecord,
    IUxrayVqaRecord,
    classify_answer,
)
from m1.dataset.images import (
    DecodedImage,
    FileImageDecoder,
    FileImageProvider,
    ImageProvider,
    ImageProviderError,
    NpzMemberImageProvider,
    build_image_provider,
    validate_image_layout,
)
from m1.dataset.records import (
    CanonicalRecord,
    CanonicalRecordError,
    MetadataValue,
    canonical_split_name,
    canonicalize_record,
    canonicalize_rows,
    decode_label_value,
    decode_metadata_value,
)
from m1.dataset.registry import DatasetError, DatasetRegistry
from m1.dataset.sources import (
    AuditCheck,
    SourceAudit,
    audit_dataset_sources,
)
from m1.dataset.spec import (
    SPEC_CONTRACT_VERSION,
    SpecValidationError,
    ArtifactLayout,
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
    validate_dataset_spec,
)

#: The production registry. FairVLMed (production) and IU-Xray
#: (annotation-only, WP-α2): unknown ids are refused by name, never defaulted.
REGISTRY = DatasetRegistry((FAIRVLMED, IU_XRAY))

#: Dataset id → adapter class. Kept in lockstep with the registry: a dataset
#: registered without an adapter is a wiring error, refused below.
ADAPTER_TYPES: dict[str, type] = {"fairvlmed": FairVLMedAdapter, "iu-xray": IUxrayAdapter}


def build_adapter(
    dataset_id: str,
    *,
    read_image: ImageReader | None = None,
    decode_metadata: MetadataDecoder | None = None,
    file_decoder: FileImageDecoder | None = None,
) -> DatasetAdapter:
    """Construct the registered adapter for ``dataset_id``.

    The registry resolves (and refuses unknown ids by name); the adapter
    class comes from :data:`ADAPTER_TYPES`. The decode seams are injected by
    the caller — this package never imports ``app`` (D21). File-images
    datasets take ``file_decoder`` (path -> payload) instead of the NPZ
    seams; the FairVLMed branch is unchanged.
    """
    spec = REGISTRY.get(dataset_id)              # unknown id → DatasetError
    adapter_type = ADAPTER_TYPES.get(dataset_id)
    if adapter_type is None:
        raise DatasetError(
            f"dataset {dataset_id!r} is registered but has no adapter — "
            f"adapters exist for: {sorted(ADAPTER_TYPES)}"
        )
    if spec.image.container == "file-images":
        adapter = adapter_type(file_decoder=file_decoder)  # type: ignore[call-arg]
    else:
        adapter = adapter_type(
            read_image=read_image, decode_metadata=decode_metadata
        )
    if adapter.spec.dataset_id != spec.dataset_id:  # pragma: no cover - invariant
        raise DatasetError(
            f"adapter for {dataset_id!r} carries spec "
            f"{adapter.spec.dataset_id!r} — registry and adapter table disagree"
        )
    return adapter


__all__ = [
    "ADAPTER_TYPES",
    "AuditCheck",
    "CanonicalRecord",
    "CanonicalRecordError",
    "CompatibilityError",
    "DecodedImage",
    "FileImageProvider",
    "ImageProvider",
    "ImageProviderError",
    "NpzMemberImageProvider",
    "CAPABILITY_COLUMN_LABELS",
    "CAPABILITY_COLUMN_SPLITS",
    "CAPABILITY_CSV_ANNOTATIONS",
    "CAPABILITY_FILE_IMAGES",
    "CAPABILITY_IMAGE_IMAGE_RETRIEVAL",
    "CAPABILITY_IN_NPZ_LABELS",
    "CAPABILITY_JSON_ANNOTATIONS",
    "CAPABILITY_LABEL_TRANSFER",
    "CAPABILITY_MULTICLASS_LABELS",
    "CAPABILITY_MULTILABEL_LABELS",
    "CAPABILITY_NPZ",
    "CAPABILITY_PAIRED_IMAGE_TEXT",
    "CAPABILITY_SIDECAR_LABELS",
    "CAPABILITY_SPLIT_DIRS",
    "CAPABILITY_SPLIT_FILES",
    "CAPABILITY_STRING_LABELS",
    "KNOWN_CAPABILITIES",
    "SPEC_CONTRACT_VERSION",
    "SpecValidationError",
    "AnnotationContract",
    "ArtifactLayout",
    "DatasetAdapter",
    "DatasetError",
    "DatasetRegistry",
    "DatasetSpec",
    "Discovery",
    "EmbeddingSpec",
    "EvalEndpoints",
    "FAIRVLMED",
    "FairVLMedAdapter",
    "ImageReader",
    "ImageSpec",
    "LabelSpec",
    "LabelValue",
    "LicenseSpec",
    "MetadataDecoder",
    "MetadataField",
    "MetadataSchema",
    "MetadataValue",
    "REGISTRY",
    "RetrievalConfig",
    "RetrievalSettings",
    "SourceAudit",
    "SplitResolution",
    "SplitSpec",
    "TaskSpec",
    "audit_dataset_sources",
    "build_adapter",
    "build_image_provider",
    "canonical_record_from_image_record",
    "canonical_split_name",
    "canonicalize_record",
    "canonicalize_rows",
    "decode_label_value",
    "decode_metadata_value",
    "describe_binding",
    "require_compatible",
    "validate_capabilities",
    "validate_dataset_spec",
    "validate_embedding_retrieval_compatibility",
    "validate_image_layout",
    "validate_records_against_spec",
]
