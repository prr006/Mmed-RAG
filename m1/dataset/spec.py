"""Frozen dataset specifications — the Phase 2 dataset abstraction (Stage 1).

A :class:`DatasetSpec` is the single home for every *dataset fact*: split
names and spellings, expected counts, image layout, metadata schema with its
verified code tables, recorded labels, the embedding binding, retrieval
display facts, evaluation endpoint descriptions, artifact naming
conventions, licence, and the research notes the UI shows.

What does NOT belong here: protocol constants (K grid, γ/τ, α, seeds, fold
counts, ``PRIMARY_K`` …). Those stay in :mod:`m1.config`, which remains the
single source of truth for the science. ``m1.config`` re-exports the dataset
facts from the FairVLMed spec under their historical names (decision D34), so
every existing ``from m1.config import …`` keeps working with identical
values.

Rules for this package:

* dataclasses are frozen — rebinding a field raises; their contents (dicts,
  tuples) are read-only by convention, exactly as the config constants were;
* nothing here imports :mod:`m1.config` (config imports this package — the
  dependency points one way only);
* code tables are data, copied verbatim from the dataset maintainers'
  authoritative data dictionary (Harvard-Ophthalmology-AI-Lab/FairCLIP
  README, CVPR 2024). An integer code with no verified table is never
  translated — callers must preserve it raw.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LicenseSpec:
    """What the dataset's licence allows, in the words this repo already uses."""

    name: str
    url: str
    terms: str


@dataclass(frozen=True, slots=True)
class SplitSpec:
    """Canonical split names, accepted spellings, and the reserved split."""

    train: str
    validation: str
    test: str
    aliases: dict[str, str]      # spelling → canonical name (read-only)
    reserved: frozenset[str]     # never consumable (D03 for FairVLMed)


@dataclass(frozen=True, slots=True)
class ImageSpec:
    """The dataset's image container: member, dtype, stored shape."""

    member: str
    dtype: str
    shape: tuple[int, int]       # rows × cols exactly as stored
    description: str

    @property
    def dims(self) -> str:
        """Dashboard display form, e.g. ``"664 x 512"``."""
        rows, cols = self.shape
        return f"{rows} x {cols}"


@dataclass(frozen=True, slots=True)
class MetadataField:
    """One canonical metadata key and where its value is read from."""

    name: str                          # stable API/JSON key
    members: tuple[str, ...]           # container members to try, in order
    kind: str                          # "age" | "code" | "text"
    codebook: dict[int, str] | None = None   # verified code table, if any


@dataclass(frozen=True, slots=True)
class MetadataSchema:
    """All metadata fields exposed for one dataset, with verification bounds."""

    fields: tuple[MetadataField, ...]
    age_min: int
    age_max: int
    codebook_source: str               # where the code tables were verified

    def aliases(self) -> dict[str, tuple[str, ...]]:
        """Canonical key → member candidates (the explorer's alias mapping)."""
        return {f.name: f.members for f in self.fields}

    def codebooks(self) -> dict[str, dict[int, str]]:
        """Canonical key → verified code table (only fields that have one)."""
        return {
            f.name: dict(f.codebook)
            for f in self.fields
            if f.codebook is not None
        }


@dataclass(frozen=True, slots=True)
class LabelSpec:
    """A recorded dataset label: where it comes from and how its codes read."""

    name: str
    sources: tuple[str, ...]
    codebook: dict[int, str]
    role: str


@dataclass(frozen=True, slots=True)
class EmbeddingSpec:
    """The frozen embedding binding: model identity and numeric contract."""

    model_id: str
    display_name: str
    tokenizer_id: str
    dim: int
    dtype: str
    precision: str
    tol: float
    context_len: int
    text_count: int


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Retrieval display/consistency facts for one dataset's baseline."""

    similarity: str
    metric: str
    k_store: int


@dataclass(frozen=True, slots=True)
class EvalEndpoints:
    """Endpoint descriptions and dataset-scoped evaluation facts."""

    p1: str
    p2: str
    subset_endpoints: tuple[str, ...]
    subgroup_keys: tuple[str, ...]
    expected_counts: dict[str, int]    # read-only by convention


@dataclass(frozen=True, slots=True)
class ArtifactLayout:
    """Conventional artifact file names for one dataset's runs (informational)."""

    records: str
    rankings: str
    summary: str
    test_labels: str


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Everything the platform needs to know about one dataset."""

    dataset_id: str
    display_name: str
    modality: str
    license: LicenseSpec
    splits: SplitSpec
    image: ImageSpec
    metadata: MetadataSchema
    labels: tuple[LabelSpec, ...]
    embedding: EmbeddingSpec
    retrieval: RetrievalConfig
    eval: EvalEndpoints
    artifact_hints: ArtifactLayout
    research_notes: tuple[str, ...] = ()
