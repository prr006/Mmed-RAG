"""Phase 2 dataset abstraction (Stages 1–2: spec, registry, adapter).

Dependency direction: ``m1.config`` → ``m1.dataset`` → stdlib + ``m1.data``
(readers delegated to, never modified). Nothing in this package imports
:mod:`m1.config` at module level, :mod:`app` at all (D21 — the two
application decode seams arrive by injection), or any
embedding/retrieval/evaluation implementation.
"""

from __future__ import annotations

from m1.dataset.adapter import (
    AnnotationContract,
    DatasetAdapter,
    Discovery,
    ImageReader,
    LabelValue,
    MetadataDecoder,
    SplitResolution,
)
from m1.dataset.fairvlmed import FAIRVLMED, FairVLMedAdapter
from m1.dataset.registry import DatasetError, DatasetRegistry
from m1.dataset.spec import (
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
)

#: The production registry. FairVLMed is the only registered dataset
#: (Phase 2 boundary): unknown ids are refused by name, never defaulted.
REGISTRY = DatasetRegistry((FAIRVLMED,))

#: Dataset id → adapter class. Kept in lockstep with the registry: a dataset
#: registered without an adapter is a wiring error, refused below.
ADAPTER_TYPES: dict[str, type] = {"fairvlmed": FairVLMedAdapter}


def build_adapter(
    dataset_id: str,
    *,
    read_image: ImageReader | None = None,
    decode_metadata: MetadataDecoder | None = None,
) -> DatasetAdapter:
    """Construct the registered adapter for ``dataset_id``.

    The registry resolves (and refuses unknown ids by name); the adapter
    class comes from :data:`ADAPTER_TYPES`. The decode seams are injected by
    the caller — this package never imports ``app`` (D21).
    """
    spec = REGISTRY.get(dataset_id)              # unknown id → DatasetError
    adapter_type = ADAPTER_TYPES.get(dataset_id)
    if adapter_type is None:
        raise DatasetError(
            f"dataset {dataset_id!r} is registered but has no adapter — "
            f"adapters exist for: {sorted(ADAPTER_TYPES)}"
        )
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
    "REGISTRY",
    "RetrievalConfig",
    "SplitResolution",
    "SplitSpec",
    "build_adapter",
]
