"""Canonical, dataset-independent records (WP2, additive).

``m1.data.schema.ImageRecord`` is FairVLMed-shaped by design (``glaucoma``,
``race``, ``gpt4_summary`` …) and every existing engine consumes it, so it
stays exactly as it is. This module adds the dataset-independent layer
*beside* it: one record type whose metadata and labels are keyed by the
names a dataset's WP1 spec declares, decoded through that spec's verified
codebooks and typed value rules.

The translation is spec-driven, never dataset-driven:

* splits resolve through ``spec.splits`` aliases (:func:`canonical_split_name`);
* metadata decodes through ``spec.metadata`` fields — missing tokens become
  ``None``, verified codes become their meanings, undocumented codes are
  preserved verbatim (never guessed, the explorer's decode contract);
* labels decode through ``spec.labels`` codebooks into the existing
  :class:`~m1.dataset.adapter.LabelValue` (already dataset-independent).

Nothing here reads files or knows a dataset's on-disk layout: callers (an
adapter, a loader, a test) supply raw values keyed by spec names. Existing
engines are untouched; WP4+ may build on these records.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from m1.data.schema import M1Error
from m1.dataset.adapter import AnnotationContract, LabelValue
from m1.dataset.spec import DatasetSpec, LabelSpec, MetadataField


class CanonicalRecordError(M1Error):
    """A raw record cannot be canonicalised against the spec — refuse, don't guess."""


@dataclass(frozen=True, slots=True)
class MetadataValue:
    """One decoded metadata value: the decoded ``value`` plus the verbatim ``raw``.

    ``value is None`` means *missing* (absent, or a declared missing token);
    it never conflates with an empty string or a zero.
    """

    field: str
    value: Any
    raw: Any = None


@dataclass(frozen=True, slots=True)
class CanonicalRecord:
    """One record of any dataset, in the spec's vocabulary.

    ``metadata_values`` holds exactly one :class:`MetadataValue` per field
    the spec declares (uniform width; absent data is ``None``-valued).
    ``label_values`` holds only the labels actually recorded for this row —
    an unlabelled record has none, mirroring ``LabelValue | None`` reads.
    ``split`` is always the spec's canonical split name.
    """

    dataset_id: str
    record_id: str
    split: str
    image_ref: str | None = None
    metadata_values: tuple[MetadataValue, ...] = ()
    label_values: tuple[LabelValue, ...] = ()
    text_values: tuple[tuple[str, str], ...] = ()

    @property
    def metadata(self) -> dict[str, MetadataValue]:
        return {item.field: item for item in self.metadata_values}

    @property
    def labels(self) -> dict[str, LabelValue]:
        return {item.name: item for item in self.label_values}

    @property
    def texts(self) -> dict[str, str]:
        return dict(self.text_values)

    def metadata_value(self, field: str) -> Any:
        """The decoded value for ``field`` (None when missing or undeclared)."""
        item = self.metadata.get(field)
        return item.value if item is not None else None

    def label(self, name: str) -> LabelValue | None:
        """The recorded label ``name``, or None when this row carries none."""
        return self.labels.get(name)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly plain dict (tuples become lists, values verbatim)."""
        return {
            "dataset_id": self.dataset_id,
            "record_id": self.record_id,
            "split": self.split,
            "image_ref": self.image_ref,
            "metadata": {
                item.field: {"value": item.value, "raw": item.raw}
                for item in self.metadata_values
            },
            "labels": {
                item.name: {
                    "code": item.code,
                    "meaning": item.meaning,
                    "source": item.source,
                }
                for item in self.label_values
            },
            "texts": dict(self.text_values),
        }


# --------------------------------------------------------------------------- #
# Split canonicalisation (spec-driven spelling resolution)
# --------------------------------------------------------------------------- #
def canonical_split_name(spec: DatasetSpec, raw: Any) -> str:
    """Resolve one raw split spelling to the spec's canonical name.

    Matching is case-insensitive over the canonical names and the declared
    aliases (mirroring :func:`m1.config.resolve_split` for FairVLMed, but
    driven by ``spec``). Unknown spellings are refused by name.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise CanonicalRecordError(
            f"dataset {spec.dataset_id!r}: split must be a non-empty string, got {raw!r}"
        )
    folded = raw.strip().lower()
    canonical = (spec.splits.train, spec.splits.validation, spec.splits.test)
    for name in canonical:
        if name.lower() == folded:
            return name
    for alias, target in spec.splits.aliases.items():
        if isinstance(alias, str) and alias.lower() == folded:
            return target
    known = sorted({*canonical, *spec.splits.aliases})
    raise CanonicalRecordError(
        f"dataset {spec.dataset_id!r}: unknown split {raw!r}; known spellings: {known}"
    )


# --------------------------------------------------------------------------- #
# Metadata decoding (spec codebooks + typed values)
# --------------------------------------------------------------------------- #
def _is_missing(field: MetadataField, raw: Any) -> bool:
    if raw is None:
        return True
    if isinstance(raw, str) and field.missing_tokens:
        return raw in field.missing_tokens or raw.strip() in field.missing_tokens
    return False


def _legacy_value_type(field: MetadataField) -> str:
    """The Stage 1 reading for fields that declare no WP1 ``value_type``."""
    if field.kind == "age":
        return "integer"
    if field.codebook is not None or field.string_codebook is not None:
        return "category"
    return "text"


def _coerce_int(field: MetadataField, raw: Any) -> int:
    if isinstance(raw, bool):
        raise CanonicalRecordError(
            f"metadata field {field.name!r}: boolean {raw!r} is not an integer"
        )
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if raw.is_integer():
            return int(raw)
        raise CanonicalRecordError(
            f"metadata field {field.name!r}: non-integral number {raw!r} refused"
        )
    if isinstance(raw, str):
        text = raw.strip()
        try:
            return int(text)
        except ValueError:
            try:
                number = float(text)
            except ValueError:
                raise CanonicalRecordError(
                    f"metadata field {field.name!r}: {raw!r} is not an integer"
                ) from None
            if number.is_integer():
                return int(number)
            raise CanonicalRecordError(
                f"metadata field {field.name!r}: non-integral number {raw!r} refused"
            ) from None
    raise CanonicalRecordError(
        f"metadata field {field.name!r}: unsupported integer source "
        f"{type(raw).__name__} {raw!r}"
    )


def _coerce_number(field: MetadataField, raw: Any) -> float:
    if isinstance(raw, bool):
        raise CanonicalRecordError(
            f"metadata field {field.name!r}: boolean {raw!r} is not a number"
        )
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw.strip())
        except ValueError:
            raise CanonicalRecordError(
                f"metadata field {field.name!r}: {raw!r} is not a number"
            ) from None
    raise CanonicalRecordError(
        f"metadata field {field.name!r}: unsupported number source "
        f"{type(raw).__name__} {raw!r}"
    )


_TRUE_TOKENS = frozenset({"true", "yes", "1"})
_FALSE_TOKENS = frozenset({"false", "no", "0"})


def _coerce_bool(field: MetadataField, raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        folded = raw.strip().lower()
        if folded in _TRUE_TOKENS:
            return True
        if folded in _FALSE_TOKENS:
            return False
    raise CanonicalRecordError(
        f"metadata field {field.name!r}: {raw!r} is not a recognised boolean"
    )


def _decode_category(field: MetadataField, raw: Any) -> Any:
    """Verified code → meaning; undocumented code → preserved verbatim."""
    if field.codebook is not None:
        code: Any = raw
        if isinstance(raw, str):
            try:
                code = int(raw.strip())
            except ValueError:
                code = raw
        if isinstance(code, int) and not isinstance(code, bool):
            meaning = field.codebook.get(code)
            if meaning is not None:
                return meaning
        return raw
    if field.string_codebook is not None:
        meaning = field.string_codebook.get(str(raw))
        return meaning if meaning is not None else raw
    return raw


def decode_metadata_value(field: MetadataField, raw: Any) -> MetadataValue:
    """Decode one raw value under its declared field, keeping ``raw`` verbatim.

    Missing (None/absent or a declared missing token) decodes to ``None``.
    Typed coercion failures are refused, never coerced silently. Numeric
    bounds (``minimum``/``maximum``) are a validation concern
    (:func:`m1.dataset.spec.validate_dataset_spec`), not re-checked here.
    """
    if _is_missing(field, raw):
        return MetadataValue(field=field.name, value=None, raw=raw)
    value_type = field.value_type or _legacy_value_type(field)
    if value_type == "integer":
        value: Any = _coerce_int(field, raw)
    elif value_type == "number":
        value = _coerce_number(field, raw)
    elif value_type == "boolean":
        value = _coerce_bool(field, raw)
    elif value_type == "category":
        value = _decode_category(field, raw)
    elif value_type in ("text", "date"):
        value = raw if isinstance(raw, str) else str(raw)
    else:
        raise CanonicalRecordError(
            f"metadata field {field.name!r}: unsupported value_type {value_type!r} — "
            "declare a supported type in the spec (see validate_dataset_spec)"
        )
    return MetadataValue(field=field.name, value=value, raw=raw)


# --------------------------------------------------------------------------- #
# Label decoding
# --------------------------------------------------------------------------- #
def decode_label_value(
    label_spec: LabelSpec, raw: Any, *, source: str
) -> LabelValue | None:
    """Decode one raw code under its label spec; None raw → None (unlabelled).

    The code is stored verbatim; ``meaning`` comes only from the spec's
    verified codebooks — an undocumented code keeps ``meaning=None``.
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise CanonicalRecordError(
            f"label {label_spec.name!r}: boolean {raw!r} is not a label code"
        )
    meaning: str | None = None
    if label_spec.codebook is not None and isinstance(raw, int):
        meaning = label_spec.codebook.get(raw)
    if meaning is None and label_spec.string_codebook is not None:
        meaning = label_spec.string_codebook.get(str(raw))
    if meaning is None and label_spec.codebook is not None and isinstance(raw, str):
        try:
            meaning = label_spec.codebook.get(int(raw.strip()))
        except ValueError:
            meaning = None
    return LabelValue(
        name=label_spec.name, code=raw, meaning=meaning, source=source
    )


# --------------------------------------------------------------------------- #
# Record assembly
# --------------------------------------------------------------------------- #
def _record_id_text(spec: DatasetSpec, raw: Any) -> str:
    if isinstance(raw, bool) or raw is None:
        raise CanonicalRecordError(
            f"dataset {spec.dataset_id!r}: record id must be present, got {raw!r}"
        )
    text = str(raw).strip()
    if not text:
        raise CanonicalRecordError(
            f"dataset {spec.dataset_id!r}: record id must be non-empty, got {raw!r}"
        )
    return text


def canonicalize_record(
    spec: DatasetSpec,
    *,
    record_id: Any,
    split: Any,
    image_ref: Any = None,
    metadata: Mapping[str, Any] | None = None,
    labels: Mapping[str, Any] | None = None,
    texts: Mapping[str, Any] | None = None,
    label_source: str = "annotation",
) -> CanonicalRecord:
    """Assemble one :class:`CanonicalRecord` from raw values keyed by spec names.

    ``metadata`` keys must be declared field names and ``labels`` keys
    declared label names — undeclared keys are refused rather than silently
    dropped (a dropped column is exactly how cohorts get misaligned).
    Declared metadata fields absent from the mapping decode as missing.
    """
    raw_metadata = dict(metadata or {})
    raw_labels = dict(labels or {})
    declared_fields = {field.name: field for field in spec.metadata.fields}
    undeclared = sorted(set(raw_metadata) - set(declared_fields))
    if undeclared:
        raise CanonicalRecordError(
            f"dataset {spec.dataset_id!r}: undeclared metadata field(s) {undeclared}; "
            f"declared: {sorted(declared_fields)}"
        )
    declared_labels = {label.name: label for label in spec.labels}
    undeclared_labels = sorted(set(raw_labels) - set(declared_labels))
    if undeclared_labels:
        raise CanonicalRecordError(
            f"dataset {spec.dataset_id!r}: undeclared label(s) {undeclared_labels}; "
            f"declared: {sorted(declared_labels)}"
        )

    metadata_values = tuple(
        decode_metadata_value(field, raw_metadata.get(field.name))
        for field in spec.metadata.fields
    )
    label_values_list: list[LabelValue] = []
    for name in sorted(raw_labels):
        decoded = decode_label_value(
            declared_labels[name], raw_labels[name], source=label_source
        )
        if decoded is not None:
            label_values_list.append(decoded)

    text_items: list[tuple[str, str]] = []
    for key, value in (texts or {}).items():
        if not isinstance(key, str) or not key.strip():
            raise CanonicalRecordError(
                f"dataset {spec.dataset_id!r}: text keys must be non-empty strings, "
                f"got {key!r}"
            )
        if value is not None:
            text_items.append((key, value if isinstance(value, str) else str(value)))

    return CanonicalRecord(
        dataset_id=spec.dataset_id,
        record_id=_record_id_text(spec, record_id),
        split=canonical_split_name(spec, split),
        image_ref=None if image_ref is None else str(image_ref),
        metadata_values=metadata_values,
        label_values=tuple(label_values_list),
        text_values=tuple(sorted(text_items)),
    )


def _first_present(row: Mapping[str, Any], columns: Iterable[str]) -> Any:
    for column in columns:
        if column in row:
            return row[column]
    return None


def _label_raw_for(
    spec: DatasetSpec, label_spec: LabelSpec, row: Mapping[str, Any],
    columns: AnnotationContract,
) -> Any:
    """The raw label value: the column named for this label, else the sole label column."""
    named = [c for c in columns.label_columns if c.lower() == label_spec.name.lower()]
    candidates = named or (list(columns.label_columns) if len(spec.labels) == 1 else [])
    for column in candidates:
        if column in row:
            return row[column]
    return None


def canonicalize_rows(
    spec: DatasetSpec,
    rows: Iterable[Mapping[str, Any]],
    columns: AnnotationContract,
) -> list[CanonicalRecord]:
    """Canonicalise annotation rows using the adapter's column contract.

    Column *roles* come from ``columns`` (id/split/join/label/text); column
    *meanings* come from the spec. A row with no id or no split value is
    refused by name — never repaired by guessing.
    """
    out: list[CanonicalRecord] = []
    for index, row in enumerate(rows):
        record_id = _first_present(row, columns.id_columns)
        if record_id is None:
            raise CanonicalRecordError(
                f"dataset {spec.dataset_id!r}: row {index} has no id in any of "
                f"{list(columns.id_columns)} — refusing to invent one"
            )
        split_raw = _first_present(row, columns.split_columns)
        if split_raw is None:
            raise CanonicalRecordError(
                f"dataset {spec.dataset_id!r}: row {index} (id {record_id!r}) has no "
                f"split in any of {list(columns.split_columns)}"
            )
        metadata_raw: dict[str, Any] = {}
        for field in spec.metadata.fields:
            for member in field.members:
                if member in row:
                    metadata_raw[field.name] = row[member]
                    break
        labels_raw: dict[str, Any] = {}
        for label_spec in spec.labels:
            raw_label = _label_raw_for(spec, label_spec, row, columns)
            if raw_label is not None:
                labels_raw[label_spec.name] = raw_label
        texts_raw: dict[str, Any] = {}
        for column in columns.text_columns:
            if column in row and row[column] is not None:
                texts_raw[column] = row[column]
        join_value = _first_present(row, columns.join_columns)
        out.append(
            canonicalize_record(
                spec,
                record_id=record_id,
                split=split_raw,
                image_ref=None if join_value is None else str(join_value),
                metadata=metadata_raw,
                labels=labels_raw,
                texts=texts_raw,
                label_source="annotation",
            )
        )
    return out
