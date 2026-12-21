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

import math
from dataclasses import dataclass, field


#: Current frozen-spec contract version. Stage 6 WP1 extended the Stage 1/2
#: dataclasses additively: every v2 field has a legacy-compatible default, so
#: specs constructed with the Stage 1/2 arguments keep their meaning and the
#: FairVLMed values (and therefore ``m1.config`` re-exports and the frozen
#: ``config_digest()``) are unchanged.
SPEC_CONTRACT_VERSION: int = 2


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
    # WP1 (additive): optional human-facing labels keyed by canonical split
    # name. Empty preserves the legacy behaviour (consumers use the canonical
    # names themselves).
    display_names: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ImageSpec:
    """The dataset's image container: member, dtype, stored shape."""

    member: str
    dtype: str
    # Stored dimensions: 2-D ``(rows, cols)`` for a single channel, 3-D
    # ``(rows, cols, channels)`` / ``(channels, rows, cols)`` for multi-channel
    # (see ``channel_order``), or ``None`` when dimensions are not fixed by
    # the format. FairVLMed's ``(664, 512)`` is unchanged. Even when
    # ``shape is None`` (variable spatial dimensions), the channel layout
    # (``channels``/``channel_order``) remains declared and validated.
    shape: tuple[int, ...] | None
    description: str
    # WP1 (additive): how the image is stored/decoded. The defaults reproduce
    # the Stage 1 meaning exactly (one NPZ member, single channel); a new
    # dataset declares its container instead of relying on those defaults.
    container: str = "npz"
    decoder: str = "npz-member"
    path_pattern: str | None = None
    channels: int = 1
    channel_order: str = "gray"
    preview_transform: str | None = None

    @property
    def dims(self) -> str:
        """Dashboard display form, e.g. ``"664 x 512"``.

        Unspecified dimensions (``shape is None``) display as ``"variable"``
        rather than inventing a size.
        """
        if self.shape is None:
            return "variable"
        return " x ".join(str(int(v)) for v in self.shape)


@dataclass(frozen=True, slots=True)
class MetadataField:
    """One canonical metadata key and where its value is read from."""

    name: str                          # stable API/JSON key
    members: tuple[str, ...]           # container members to try, in order
    kind: str                          # "age" | "code" | "text"
    codebook: dict[int, str] | None = None   # verified code table, if any
    # WP1 (additive): typed/descriptive refinements. ``None``/empty preserves
    # the Stage 1 interpretation (only ``kind`` + integer ``codebook``);
    # new datasets should declare these explicitly. ``string_codebook`` is
    # separate so the legacy integer codebooks are untouched.
    value_type: str | None = None      # e.g. "integer", "number", "category"
    display_label: str | None = None
    required: bool = False
    missing_tokens: tuple[str, ...] = ()
    unit: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    subgroup: bool = False
    string_codebook: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class MetadataSchema:
    """All metadata fields exposed for one dataset, with verification bounds.

    ``age_min``/``age_max``/``codebook_source`` are ``None`` when not
    applicable (no ``age``-kind field / no codebooks) — explicit N/A, never
    fabricated placeholder values. ``validate_dataset_spec`` ties them to
    the fields that need them one-directionally: an ``age`` field requires
    bounds and a codebook requires a source (bounds/source present without
    such a field remains allowed — this check never invents a field).
    """

    fields: tuple[MetadataField, ...]
    age_min: int | None
    age_max: int | None
    codebook_source: str | None        # where the code tables were verified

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

    def string_codebooks(self) -> dict[str, dict[str, str]]:
        """Canonical key → verified string-code table (WP1, additive)."""
        return {
            f.name: dict(f.string_codebook)
            for f in self.fields
            if f.string_codebook is not None
        }

    def field_by_name(self, name: str) -> MetadataField:
        """Return the declared field named ``name``; refuse to guess."""
        for item in self.fields:
            if item.name == name:
                return item
        raise KeyError(name)


@dataclass(frozen=True, slots=True)
class LabelSpec:
    """A recorded dataset label: where it comes from and how its codes read."""

    name: str
    sources: tuple[str, ...]
    codebook: dict[int, str]
    role: str
    # WP1 (additive): label-kind semantics. The default is deliberately
    # ``"unspecified"``: a legacy constructor must never silently acquire
    # binary (or any other) semantics from its codebook alone. FairVLMed
    # declares ``"binary"`` explicitly. ``string_codebook`` never replaces
    # the legacy integer table.
    kind: str = "unspecified"
    display_name: str | None = None
    positive_codes: tuple[int | str, ...] = ()
    negative_codes: tuple[int | str, ...] = ()
    missing_codes: tuple[int | str, ...] = ()
    unknown_codes: tuple[int | str, ...] = ()
    multi_label: bool = False
    applicable_metrics: tuple[str, ...] = ()
    string_codebook: dict[str, str] | None = None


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
    # WP1 (additive): binding refinements. Defaults preserve the Stage 1
    # contract (unit-norm rows within ``tol``); nothing here is read by the
    # current engines, so declaring it cannot change a number.
    normalization: str = "l2"
    preprocessing_profile: str = ""
    model_revision: str | None = None
    checkpoint_sha256: str | None = None
    text_field: str | None = None


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Retrieval display/consistency facts for one dataset's baseline."""

    similarity: str
    metric: str
    k_store: int
    # WP1 (additive): the default tie-break is the one ``RankingPlan`` has
    # always used; declaring it here changes no ordering.
    tie_break: str = "score_desc,id_asc"
    similarity_transform: str | None = None


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """One dataset-declared evaluation/retrieval task (WP1, descriptive).

    This records *which* splits, label, metrics, and claim scope a task
    uses. It deliberately changes no engine behaviour in WP1: FairVLMed's
    ``P1``/``P2`` tasks below describe the constructions that already exist,
    and later work packages are what consume them.
    """

    task_id: str
    kind: str                            # e.g. "paired_image_text", "label_transfer"
    description: str = ""
    query_split: str | None = None       # canonical split name from SplitSpec
    corpus_split: str | None = None      # canonical split name from SplitSpec
    label_name: str | None = None
    metrics: tuple[str, ...] = ()
    claim_scope: str | None = None
    deferred: bool = False


@dataclass(frozen=True, slots=True)
class EvalEndpoints:
    """Endpoint descriptions and dataset-scoped evaluation facts."""

    p1: str
    p2: str
    subset_endpoints: tuple[str, ...]
    subgroup_keys: tuple[str, ...]
    expected_counts: dict[str, int]    # read-only by convention
    # WP1 (additive): structured task declarations. Empty preserves every
    # legacy consumer (they read ``p1``/``p2`` prose or hard-coded tracks).
    tasks: tuple[TaskSpec, ...] = ()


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
    # WP1 (additive): spec contract version (see SPEC_CONTRACT_VERSION).
    contract_version: int = SPEC_CONTRACT_VERSION


# --------------------------------------------------------------------------- #
# Explicit v2 validation (WP1 review hardening; opt-in, never on construction)
# --------------------------------------------------------------------------- #
class SpecValidationError(ValueError):
    """A v2 spec declaration is malformed or internally inconsistent."""


_SUPPORTED_METADATA_KINDS = frozenset({"age", "code", "text"})
_SUPPORTED_METADATA_VALUE_TYPES = frozenset(
    {"integer", "number", "category", "text", "boolean", "date"}
)
_SUPPORTED_LABEL_KINDS = frozenset({"binary", "multiclass", "multilabel", "ordinal"})
_SUPPORTED_CHANNEL_COUNTS = frozenset({1, 2, 3, 4})
_SUPPORTED_CHANNEL_ORDERS: dict[str, frozenset[int]] = {
    "gray": frozenset({1}),
    "gray_alpha": frozenset({2}),
    "RGB": frozenset({3}),
    "BGR": frozenset({3}),
    "RGBA": frozenset({4}),
    "BGRA": frozenset({4}),
    "HWC": frozenset({1, 3, 4}),
    "CHW": frozenset({1, 3, 4}),
}
_SUPPORTED_NORMALIZATIONS = frozenset({"l2", "none"})
_SUPPORTED_SIMILARITIES = frozenset({"cosine", "dot", "inner_product"})
_SUPPORTED_METRICS = frozenset({"cosine", "ip"})
_SIMILARITY_METRIC_PAIRS = frozenset(
    {("cosine", "cosine"), ("dot", "ip"), ("inner_product", "ip")}
)
_SUPPORTED_TIE_BREAKS = frozenset({"score_desc,id_asc", "score_desc,id_desc"})
_SUPPORTED_TASK_KINDS = frozenset({"paired_image_text", "label_transfer", "image_image"})


def _spec_fail(message: str) -> None:
    raise SpecValidationError(message)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        # Huge ints (e.g. 10**400) overflow float() — refuse, never leak.
        return False


def _require_nonempty_str(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _spec_fail(f"{what} must be a non-empty string, got {value!r}")
    return value


def _require_str(value: object, what: str) -> str:
    """Type-check before any set/dict membership test (unhashable-safe)."""
    if not isinstance(value, str):
        _spec_fail(f"{what} must be a string, got {value!r}")
    return value


def _require_str_tuple(value: object, what: str) -> tuple[str, ...]:
    if not isinstance(value, tuple) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        _spec_fail(f"{what} must be a tuple of non-empty strings, got {value!r}")
    return value


def _require_positive_int(value: object, what: str) -> int:
    if not _is_int(value) or int(value) < 1:
        _spec_fail(f"{what} must be a positive integer, got {value!r}")
    return int(value)


def _code_tuple(value: object, what: str) -> tuple[int | str, ...]:
    if not isinstance(value, tuple) or any(
        isinstance(item, bool) or not isinstance(item, (int, str)) for item in value
    ):
        _spec_fail(f"{what} must be a tuple of int/str codes, got {value!r}")
    return value


def validate_dataset_spec(spec: DatasetSpec) -> DatasetSpec:
    """Validate an explicit v2 spec declaration; refuse malformed contracts.

    Opt-in by design: constructors never call this, so legacy Stage 1/2
    specs keep constructing exactly as before. Callers that claim a v2
    contract (the FairVLMed baseline, future adapters, tests) validate
    explicitly. Returns ``spec`` unchanged on success.
    """
    if not isinstance(spec, DatasetSpec):
        _spec_fail(f"expected a DatasetSpec, got {type(spec).__name__}")
    if spec.contract_version != SPEC_CONTRACT_VERSION:
        _spec_fail(
            f"contract_version must be {SPEC_CONTRACT_VERSION}, got {spec.contract_version!r}"
        )
    _require_nonempty_str(spec.dataset_id, "dataset_id")
    if spec.dataset_id != spec.dataset_id.strip():
        _spec_fail(f"dataset_id must be unpadded, got {spec.dataset_id!r}")
    _require_nonempty_str(spec.display_name, "display_name")
    _require_nonempty_str(spec.modality, "modality")
    if not isinstance(spec.license, LicenseSpec):
        _spec_fail(f"license must be a LicenseSpec, got {type(spec.license).__name__}")
    _require_nonempty_str(spec.license.name, "license.name")
    _require_nonempty_str(spec.license.url, "license.url")
    _require_nonempty_str(spec.license.terms, "license.terms")

    # -- splits ------------------------------------------------------------ #
    if not isinstance(spec.splits, SplitSpec):
        _spec_fail(f"splits must be a SplitSpec, got {type(spec.splits).__name__}")
    splits = spec.splits
    canonical = (splits.train, splits.validation, splits.test)
    for role, name in zip(("train", "validation", "test"), canonical):
        _require_nonempty_str(name, f"splits.{role}")
    if len(set(canonical)) != 3:
        _spec_fail(f"canonical split names must be distinct, got {canonical!r}")
    if not isinstance(splits.aliases, dict):
        _spec_fail("splits.aliases must be a dict of spelling → canonical name")
    for alias, target in splits.aliases.items():
        _require_nonempty_str(alias, "splits.aliases key")
        _require_str(target, f"splits.aliases[{alias!r}]")
        if target not in canonical:
            _spec_fail(
                f"splits.aliases[{alias!r}]={target!r} is not a canonical split {canonical!r}"
            )
        if alias in canonical and target != alias:
            _spec_fail(
                f"splits.aliases[{alias!r}]={target!r} shadows canonical split "
                f"{alias!r} with a conflicting target"
            )
    if not isinstance(splits.reserved, (frozenset, set)):
        _spec_fail("splits.reserved must be a frozenset of canonical split names")
    for name in splits.reserved:
        if name not in canonical:
            _spec_fail(f"splits.reserved contains non-canonical split {name!r}")
    if not isinstance(splits.display_names, dict):
        _spec_fail("splits.display_names must be a dict keyed by canonical split name")
    for name, label in splits.display_names.items():
        if name not in canonical:
            _spec_fail(f"splits.display_names key {name!r} is not a canonical split")
        _require_nonempty_str(label, f"splits.display_names[{name!r}]")

    # -- image ------------------------------------------------------------- #
    if not isinstance(spec.image, ImageSpec):
        _spec_fail(f"image must be an ImageSpec, got {type(spec.image).__name__}")
    image = spec.image
    _require_nonempty_str(image.member, "image.member")
    _require_nonempty_str(image.dtype, "image.dtype")
    _require_nonempty_str(image.container, "image.container")
    _require_nonempty_str(image.decoder, "image.decoder")
    if image.path_pattern is not None:
        _require_nonempty_str(image.path_pattern, "image.path_pattern")
    if not _is_int(image.channels) or image.channels not in _SUPPORTED_CHANNEL_COUNTS:
        _spec_fail(
            f"image.channels must be a supported channel count "
            f"{sorted(_SUPPORTED_CHANNEL_COUNTS)}, got {image.channels!r}"
        )
    _require_str(image.channel_order, "image.channel_order")
    if image.channel_order not in _SUPPORTED_CHANNEL_ORDERS:
        _spec_fail(
            f"image.channel_order {image.channel_order!r} is not supported; "
            f"known: {sorted(_SUPPORTED_CHANNEL_ORDERS)}"
        )
    if image.channels not in _SUPPORTED_CHANNEL_ORDERS[image.channel_order]:
        _spec_fail(
            f"image.channel_order {image.channel_order!r} is incompatible with "
            f"image.channels={image.channels!r}"
        )
    # shape=None means spatial dimensions are variable — but the channel
    # layout (channels/channel_order, validated just above) remains known
    # and mandatory even then.
    if image.shape is not None:
        if (
            not isinstance(image.shape, tuple)
            or len(image.shape) not in (2, 3)
            or any(not _is_int(v) or int(v) < 1 for v in image.shape)
        ):
            _spec_fail(
                f"image.shape must be None or a 2-/3-tuple of positive ints, "
                f"got {image.shape!r}"
            )
        if image.channel_order == "gray":
            if len(image.shape) != 2:
                _spec_fail("image.shape for channel_order 'gray' must be 2-D (rows, cols)")
        elif image.channel_order == "CHW":
            if len(image.shape) != 3 or image.shape[0] != image.channels:
                _spec_fail(
                    "image.shape for channel_order 'CHW' must be (channels, rows, cols)"
                )
        else:  # channel-last orders
            if len(image.shape) != 3 or image.shape[-1] != image.channels:
                _spec_fail(
                    "image.shape for a channel-last order must be (rows, cols, channels)"
                )

    # -- metadata ---------------------------------------------------------- #
    if not isinstance(spec.metadata, MetadataSchema):
        _spec_fail(
            f"metadata must be a MetadataSchema, got {type(spec.metadata).__name__}"
        )
    metadata = spec.metadata
    age_min, age_max = metadata.age_min, metadata.age_max
    if (age_min is None) != (age_max is None):
        _spec_fail(
            "metadata.age_min/age_max must be both integers or both None "
            f"(got age_min={age_min!r}, age_max={age_max!r}) — None means "
            "'no age field' (not applicable), never one-sided"
        )
    if age_min is not None and age_max is not None:
        if not _is_int(age_min) or not _is_int(age_max):
            _spec_fail("metadata.age_min/age_max must be integers or None")
        if int(age_min) > int(age_max):
            _spec_fail(
                f"metadata age range is inverted: {age_min!r} > {age_max!r}"
            )
    if metadata.codebook_source is not None:
        _require_nonempty_str(metadata.codebook_source, "metadata.codebook_source")
    if not isinstance(metadata.fields, tuple):
        _spec_fail("metadata.fields must be a tuple of MetadataField")
    # N/A tie rules (WP-α1b): None means "not applicable" — a declared
    # age-kind field requires bounds, a declared codebook requires a source.
    # The field loop below refuses non-MetadataField entries regardless.
    _declared = [f for f in metadata.fields if isinstance(f, MetadataField)]
    if age_min is None and any(f.kind == "age" for f in _declared):
        _spec_fail(
            "metadata: an 'age'-kind field is declared but age_min/age_max "
            "are None (not applicable) — age bounds are required whenever "
            "an age field exists"
        )
    if metadata.codebook_source is None and any(
        f.codebook is not None or f.string_codebook is not None for f in _declared
    ):
        _spec_fail(
            "metadata: a field declares a codebook but codebook_source is "
            "None (not applicable) — a verified codebook source is required "
            "whenever a codebook exists"
        )
    seen_fields: set[str] = set()
    for item in metadata.fields:
        if not isinstance(item, MetadataField):
            _spec_fail(
                f"metadata.fields entries must be MetadataField, got {type(item).__name__}"
            )
        _require_nonempty_str(item.name, "metadata field name")
        if item.name in seen_fields:
            _spec_fail(f"duplicate metadata field name {item.name!r}")
        seen_fields.add(item.name)
        _require_str_tuple(item.members, f"metadata field {item.name!r} members")
        if not item.members:
            _spec_fail(f"metadata field {item.name!r} must declare at least one member")
        _require_str(item.kind, f"metadata field {item.name!r} kind")
        if item.kind not in _SUPPORTED_METADATA_KINDS:
            _spec_fail(
                f"metadata field {item.name!r} kind {item.kind!r} is not supported; "
                f"known: {sorted(_SUPPORTED_METADATA_KINDS)}"
            )
        if item.value_type is None:
            _spec_fail(
                f"metadata field {item.name!r} must declare an explicit value_type "
                "for a v2 spec (got None)"
            )
        _require_str(item.value_type, f"metadata field {item.name!r} value_type")
        if item.value_type not in _SUPPORTED_METADATA_VALUE_TYPES:
            _spec_fail(
                f"metadata field {item.name!r} value_type {item.value_type!r} is not "
                f"supported; known: {sorted(_SUPPORTED_METADATA_VALUE_TYPES)}"
            )
        if item.kind == "age" and item.value_type not in {"integer", "number"}:
            _spec_fail(f"metadata field {item.name!r}: age kind requires integer/number")
        if item.kind == "code" and item.value_type != "category":
            _spec_fail(f"metadata field {item.name!r}: code kind requires category")
        if item.kind == "text" and item.value_type not in {
            "text",
            "number",
            "boolean",
            "date",
        }:
            _spec_fail(
                f"metadata field {item.name!r}: text kind requires "
                "text/number/boolean/date"
            )
        if type(item.required) is not bool or type(item.subgroup) is not bool:
            _spec_fail(f"metadata field {item.name!r} required/subgroup must be bool")
        # Blank is a legitimate missing token (empty CSV cell), so only the
        # string type is enforced here — unlike the non-empty tuples above.
        if not isinstance(item.missing_tokens, tuple) or any(
            not isinstance(token, str) for token in item.missing_tokens
        ):
            _spec_fail(
                f"metadata field {item.name!r} missing_tokens must be a tuple "
                f"of strings, got {item.missing_tokens!r}"
            )
        if item.unit is not None:
            _require_nonempty_str(item.unit, f"metadata field {item.name!r} unit")
        for bound_name, bound in (("minimum", item.minimum), ("maximum", item.maximum)):
            if bound is not None and not _is_finite_number(bound):
                _spec_fail(
                    f"metadata field {item.name!r} {bound_name} must be a finite "
                    f"number or None, got {bound!r}"
                )
        if (
            item.minimum is not None
            and item.maximum is not None
            and float(item.minimum) > float(item.maximum)
        ):
            _spec_fail(f"metadata field {item.name!r} range is inverted")
        if item.codebook and item.string_codebook:
            _spec_fail(
                f"metadata field {item.name!r} declares both an integer and a "
                "string codebook — declare exactly one"
            )
        if item.codebook is not None:
            if not isinstance(item.codebook, dict) or any(
                not _is_int(k) or not isinstance(v, str) or not v.strip()
                for k, v in item.codebook.items()
            ):
                _spec_fail(f"metadata field {item.name!r} codebook must map int → str")
        if item.string_codebook is not None:
            if not isinstance(item.string_codebook, dict) or any(
                not isinstance(k, str)
                or not k.strip()
                or not isinstance(v, str)
                or not v.strip()
                for k, v in item.string_codebook.items()
            ):
                _spec_fail(
                    f"metadata field {item.name!r} string_codebook must map str → str"
                )

    # -- labels ------------------------------------------------------------ #
    if not isinstance(spec.labels, tuple):
        _spec_fail("labels must be a tuple of LabelSpec")
    seen_labels: set[str] = set()
    for label in spec.labels:
        if not isinstance(label, LabelSpec):
            _spec_fail(f"labels entries must be LabelSpec, got {type(label).__name__}")
        _require_nonempty_str(label.name, "label name")
        if label.name in seen_labels:
            _spec_fail(f"duplicate label name {label.name!r}")
        seen_labels.add(label.name)
        _require_str_tuple(label.sources, f"label {label.name!r} sources")
        if not label.sources:
            _spec_fail(f"label {label.name!r} must declare at least one source")
        _require_str(label.kind, f"label {label.name!r} kind")
        if label.kind == "unspecified":
            _spec_fail(
                f"label {label.name!r} kind is 'unspecified' — a v2 spec must "
                "declare its label kind explicitly"
            )
        if label.kind not in _SUPPORTED_LABEL_KINDS:
            _spec_fail(
                f"label {label.name!r} kind {label.kind!r} is not supported; "
                f"known: {sorted(_SUPPORTED_LABEL_KINDS)}"
            )
        if type(label.multi_label) is not bool:
            _spec_fail(f"label {label.name!r} multi_label must be bool")
        if label.kind == "multilabel" and not label.multi_label:
            _spec_fail(f"label {label.name!r}: kind 'multilabel' requires multi_label=True")
        if label.kind != "multilabel" and label.multi_label:
            _spec_fail(f"label {label.name!r}: multi_label=True requires kind 'multilabel'")
        groups = {
            "positive_codes": set(
                _code_tuple(label.positive_codes, f"label {label.name!r} positive_codes")
            ),
            "negative_codes": set(
                _code_tuple(label.negative_codes, f"label {label.name!r} negative_codes")
            ),
            "missing_codes": set(
                _code_tuple(label.missing_codes, f"label {label.name!r} missing_codes")
            ),
            "unknown_codes": set(
                _code_tuple(label.unknown_codes, f"label {label.name!r} unknown_codes")
            ),
        }
        names = list(groups)
        for i, left in enumerate(names):
            for right in names[i + 1 :]:
                overlap = groups[left] & groups[right]
                if overlap:
                    _spec_fail(
                        f"label {label.name!r} codes overlap between {left} and "
                        f"{right}: {sorted(overlap, key=repr)}"
                    )
        known_codes: set[int | str] = set()
        if label.codebook:
            if not isinstance(label.codebook, dict) or any(
                not _is_int(k) or not isinstance(v, str) or not v.strip()
                for k, v in label.codebook.items()
            ):
                _spec_fail(f"label {label.name!r} codebook must map int → str")
            known_codes.update(label.codebook)
        if label.string_codebook:
            if not isinstance(label.string_codebook, dict) or any(
                not isinstance(k, str)
                or not k.strip()
                or not isinstance(v, str)
                or not v.strip()
                for k, v in label.string_codebook.items()
            ):
                _spec_fail(f"label {label.name!r} string_codebook must map str → str")
            known_codes.update(label.string_codebook)
        if known_codes:
            for group_name in ("positive_codes", "negative_codes"):
                stray = groups[group_name] - known_codes
                if stray:
                    _spec_fail(
                        f"label {label.name!r} {group_name} {sorted(stray, key=repr)} "
                        "are absent from the declared codebook(s)"
                    )
        if label.kind == "binary" and (not groups["positive_codes"] or not groups["negative_codes"]):
            _spec_fail(
                f"label {label.name!r}: binary kind requires non-empty "
                "positive_codes and negative_codes"
            )
        _require_str_tuple(
            label.applicable_metrics, f"label {label.name!r} applicable_metrics"
        )

    # -- embedding --------------------------------------------------------- #
    if not isinstance(spec.embedding, EmbeddingSpec):
        _spec_fail(
            f"embedding must be an EmbeddingSpec, got {type(spec.embedding).__name__}"
        )
    embedding = spec.embedding
    _require_nonempty_str(embedding.model_id, "embedding.model_id")
    _require_nonempty_str(embedding.display_name, "embedding.display_name")
    _require_nonempty_str(embedding.tokenizer_id, "embedding.tokenizer_id")
    _require_nonempty_str(embedding.dtype, "embedding.dtype")
    _require_nonempty_str(embedding.precision, "embedding.precision")
    _require_positive_int(embedding.dim, "embedding.dim")
    _require_positive_int(embedding.context_len, "embedding.context_len")
    _require_positive_int(embedding.text_count, "embedding.text_count")
    if not _is_finite_number(embedding.tol) or float(embedding.tol) < 0:
        _spec_fail(f"embedding.tol must be a finite non-negative number, got {embedding.tol!r}")
    _require_str(embedding.normalization, "embedding.normalization")
    if embedding.normalization not in _SUPPORTED_NORMALIZATIONS:
        _spec_fail(
            f"embedding.normalization {embedding.normalization!r} is not supported; "
            f"known: {sorted(_SUPPORTED_NORMALIZATIONS)}"
        )
    if not isinstance(embedding.preprocessing_profile, str):
        _spec_fail("embedding.preprocessing_profile must be a string")
    if embedding.model_revision is not None:
        _require_nonempty_str(embedding.model_revision, "embedding.model_revision")
    if embedding.checkpoint_sha256 is not None:
        digest = embedding.checkpoint_sha256
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in digest)
        ):
            _spec_fail("embedding.checkpoint_sha256 must be None or a 64-hex digest")
    if embedding.text_field is not None:
        _require_nonempty_str(embedding.text_field, "embedding.text_field")

    # -- retrieval --------------------------------------------------------- #
    if not isinstance(spec.retrieval, RetrievalConfig):
        _spec_fail(
            f"retrieval must be a RetrievalConfig, got {type(spec.retrieval).__name__}"
        )
    retrieval = spec.retrieval
    _require_str(retrieval.similarity, "retrieval.similarity")
    if retrieval.similarity not in _SUPPORTED_SIMILARITIES:
        _spec_fail(
            f"retrieval.similarity {retrieval.similarity!r} is not supported; "
            f"known: {sorted(_SUPPORTED_SIMILARITIES)}"
        )
    _require_str(retrieval.metric, "retrieval.metric")
    if retrieval.metric not in _SUPPORTED_METRICS:
        _spec_fail(
            f"retrieval.metric {retrieval.metric!r} is not supported; "
            f"known: {sorted(_SUPPORTED_METRICS)}"
        )
    if (retrieval.similarity, retrieval.metric) not in _SIMILARITY_METRIC_PAIRS:
        _spec_fail(
            f"retrieval similarity/metric pair "
            f"{(retrieval.similarity, retrieval.metric)!r} is incompatible; "
            f"supported: {sorted(_SIMILARITY_METRIC_PAIRS)}"
        )
    _require_positive_int(retrieval.k_store, "retrieval.k_store")
    _require_str(retrieval.tie_break, "retrieval.tie_break")
    if retrieval.tie_break not in _SUPPORTED_TIE_BREAKS:
        _spec_fail(
            f"retrieval.tie_break {retrieval.tie_break!r} is not supported; "
            f"known: {sorted(_SUPPORTED_TIE_BREAKS)}"
        )
    if retrieval.similarity_transform is not None:
        _require_nonempty_str(
            retrieval.similarity_transform, "retrieval.similarity_transform"
        )

    # -- evaluation / tasks ------------------------------------------------ #
    if not isinstance(spec.eval, EvalEndpoints):
        _spec_fail(f"eval must be an EvalEndpoints, got {type(spec.eval).__name__}")
    endpoints = spec.eval
    _require_nonempty_str(endpoints.p1, "eval.p1")
    _require_nonempty_str(endpoints.p2, "eval.p2")
    subsets = _require_str_tuple(endpoints.subset_endpoints, "eval.subset_endpoints")
    if len(set(subsets)) != len(subsets):
        _spec_fail("eval.subset_endpoints contains duplicates")
    subgroups = _require_str_tuple(endpoints.subgroup_keys, "eval.subgroup_keys")
    if len(set(subgroups)) != len(subgroups):
        _spec_fail("eval.subgroup_keys contains duplicates")
    for key in subgroups:
        if key not in seen_fields:
            _spec_fail(f"eval.subgroup_keys references undeclared metadata field {key!r}")
    if not isinstance(endpoints.expected_counts, dict) or any(
        not isinstance(k, str)
        or not k.strip()
        or not _is_int(v)
        or int(v) < 0
        for k, v in endpoints.expected_counts.items()
    ):
        _spec_fail("eval.expected_counts must map non-empty strings to non-negative ints")
    if not isinstance(endpoints.tasks, tuple):
        _spec_fail("eval.tasks must be a tuple of TaskSpec")
    seen_tasks: set[str] = set()
    for task in endpoints.tasks:
        if not isinstance(task, TaskSpec):
            _spec_fail(
                f"eval.tasks entries must be TaskSpec, got {type(task).__name__}"
            )
        _require_nonempty_str(task.task_id, "task task_id")
        if task.task_id in seen_tasks:
            _spec_fail(f"duplicate task_id {task.task_id!r}")
        seen_tasks.add(task.task_id)
        _require_str(task.kind, f"task {task.task_id!r} kind")
        if task.kind not in _SUPPORTED_TASK_KINDS:
            _spec_fail(
                f"task {task.task_id!r} kind {task.kind!r} is not supported; "
                f"known: {sorted(_SUPPORTED_TASK_KINDS)}"
            )
        if not isinstance(task.description, str):
            _spec_fail(f"task {task.task_id!r} description must be a string")
        for split_name, role in (
            (task.query_split, "query_split"),
            (task.corpus_split, "corpus_split"),
        ):
            if split_name is not None:
                _require_str(split_name, f"task {task.task_id!r} {role}")
                if split_name not in canonical:
                    _spec_fail(
                        f"task {task.task_id!r} {role} {split_name!r} is not a "
                        f"canonical split {canonical!r}"
                    )
        if task.label_name is not None:
            _require_str(task.label_name, f"task {task.task_id!r} label_name")
            if task.label_name not in seen_labels:
                _spec_fail(
                    f"task {task.task_id!r} label_name {task.label_name!r} is not a "
                    "declared label"
                )
        _require_str_tuple(task.metrics, f"task {task.task_id!r} metrics")
        if task.claim_scope is not None:
            _require_nonempty_str(task.claim_scope, f"task {task.task_id!r} claim_scope")
        if type(task.deferred) is not bool:
            _spec_fail(f"task {task.task_id!r} deferred must be bool")

    # -- artifacts / notes ------------------------------------------------- #
    if not isinstance(spec.artifact_hints, ArtifactLayout):
        _spec_fail(
            "artifact_hints must be an ArtifactLayout, got "
            f"{type(spec.artifact_hints).__name__}"
        )
    hints = spec.artifact_hints
    for name in ("records", "rankings", "summary", "test_labels"):
        _require_nonempty_str(getattr(hints, name), f"artifact_hints.{name}")
    _require_str_tuple(spec.research_notes, "research_notes")
    return spec
