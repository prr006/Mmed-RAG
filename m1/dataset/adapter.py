"""DatasetAdapter protocol and adapter-level result types (Phase 2, Stage 2).

The protocol is the seam between the platform and one dataset's reality:
discovery, split evidence, annotation contract, records, and the three read
paths (image, metadata, labels). Harvard-FairVLMed is the first and only
implementation (``m1.dataset.fairvlmed.FairVLMedAdapter``).

D21 / dependency inversion
--------------------------
This package never imports ``app``. The two decode seams that live in the
application layer — NPZ image decoding and the six-key metadata decoder —
are *injected as callables* at construction; an adapter without them raises
a wiring error that names the application function to inject, rather than
reaching into the app itself. Gate G-DATASET parses this package's AST and
fails if any ``import app`` appears.

Everything else delegates to existing ``m1.data`` readers without modifying
them: split/join evidence → ``m1.data.source``, records →
``m1.data.annotations.load_images``, label scalars → ``m1.data.npz``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Protocol, runtime_checkable

from m1.data.schema import ImageRecord
from m1.dataset.spec import DatasetSpec

#: ``(path, member) -> decoded image payload``. Wired from the application
#: layer (e.g. ``app.npz_image.read_image_member``); the adapter passes
#: ``spec.image.member`` so the member name stays spec-driven.
ImageReader = Callable[[Path, str], object]

#: ``path -> decoded six-key metadata mapping``. Wired from the application
#: layer (e.g. ``app.explorer.decode_record_metadata``).
MetadataDecoder = Callable[[Path], object]


# --------------------------------------------------------------------------- #
# Capability vocabulary (WP1, additive)
# --------------------------------------------------------------------------- #
# ``DatasetAdapter.capabilities`` remains a plain ``frozenset[str]``; these
# constants name the known strings so adapters/tests do not scatter literals.
# The first six are the FairVLMed strings exactly as before. The rest declare
# support a future adapter may claim; claiming one changes no behaviour in
# WP1 — it is a contract statement later work packages may rely on.
CAPABILITY_NPZ = "npz"
CAPABILITY_FILE_IMAGES = "file-images"
CAPABILITY_CSV_ANNOTATIONS = "csv-annotations"
CAPABILITY_JSON_ANNOTATIONS = "json-annotations"
CAPABILITY_SPLIT_DIRS = "split-dirs"
CAPABILITY_SPLIT_FILES = "split-files"
CAPABILITY_COLUMN_SPLITS = "column-splits"
CAPABILITY_IN_NPZ_LABELS = "in-npz-labels"
CAPABILITY_SIDECAR_LABELS = "sidecar-labels"
CAPABILITY_COLUMN_LABELS = "column-labels"
CAPABILITY_STRING_LABELS = "string-labels"
CAPABILITY_MULTICLASS_LABELS = "multiclass-labels"
CAPABILITY_MULTILABEL_LABELS = "multilabel-labels"
CAPABILITY_PAIRED_IMAGE_TEXT = "paired-image-text"
CAPABILITY_IMAGE_IMAGE_RETRIEVAL = "image-image-retrieval"
CAPABILITY_LABEL_TRANSFER = "label-transfer"

KNOWN_CAPABILITIES: frozenset[str] = frozenset(
    {
        CAPABILITY_NPZ,
        CAPABILITY_FILE_IMAGES,
        CAPABILITY_CSV_ANNOTATIONS,
        CAPABILITY_JSON_ANNOTATIONS,
        CAPABILITY_SPLIT_DIRS,
        CAPABILITY_SPLIT_FILES,
        CAPABILITY_COLUMN_SPLITS,
        CAPABILITY_IN_NPZ_LABELS,
        CAPABILITY_SIDECAR_LABELS,
        CAPABILITY_COLUMN_LABELS,
        CAPABILITY_STRING_LABELS,
        CAPABILITY_MULTICLASS_LABELS,
        CAPABILITY_MULTILABEL_LABELS,
        CAPABILITY_PAIRED_IMAGE_TEXT,
        CAPABILITY_IMAGE_IMAGE_RETRIEVAL,
        CAPABILITY_LABEL_TRANSFER,
    }
)


def validate_capabilities(capabilities: Iterable[str]) -> frozenset[str]:
    """Return ``capabilities`` as a frozenset, refusing unknown/empty claims.

    Opt-in contract check: nothing in the current engines calls this, so an
    adapter with a legacy/custom capability string keeps working until a
    later work package starts relying on the vocabulary.

    Malformed input (a bare string, a non-iterable, unhashable entries, or
    non-string/blank entries) is refused with ``ValueError`` — never with an
    incidental ``TypeError``/sorting failure from set operations.
    """
    if isinstance(capabilities, (str, bytes)):
        raise ValueError(
            "malformed adapter capabilities: a single string is not a "
            "collection of capabilities"
        )
    try:
        items = list(capabilities)
    except TypeError as exc:
        raise ValueError(
            f"malformed adapter capabilities: not iterable ({exc})"
        ) from exc
    if not items:
        raise ValueError("adapter capabilities must be non-empty — refuse to guess")
    malformed: list[str] = []
    for value in items:
        try:
            hash(value)
        except TypeError:
            malformed.append(repr(value))
            continue
        if not isinstance(value, str) or not value.strip():
            malformed.append(repr(value))
    if malformed:
        raise ValueError(f"malformed adapter capabilities: {sorted(malformed)}")
    values = frozenset(items)
    unknown = sorted(values - KNOWN_CAPABILITIES)
    if unknown:
        raise ValueError(
            f"unknown adapter capabilities {unknown}; "
            f"known: {sorted(KNOWN_CAPABILITIES)}"
        )
    return values


@dataclass(frozen=True, slots=True)
class Discovery:
    """What exists under a dataset root — names and counts only, no payloads."""

    root: Path
    split_dirs: tuple[str, ...]      # top-level directories, sorted
    csv_files: tuple[Path, ...]      # every *.csv found, sorted
    npz_count: int                   # every *.npz found


@dataclass(frozen=True, slots=True)
class SplitResolution:
    """Authoritative split evidence (D28) plus the annotation join key (U4)."""

    source: str                      # "directories" | "split_files" | "data_summary_column"
    detail: str
    counts: Mapping[str, int]        # per-split counts when the evidence carries them
    join_column: str | None = None   # None when no annotation header was available


@dataclass(frozen=True, slots=True)
class AnnotationContract:
    """Which columns the adapter's record loader accepts, and what they mean."""

    id_columns: tuple[str, ...]
    split_columns: tuple[str, ...]
    join_columns: tuple[str, ...]
    label_columns: tuple[str, ...]
    text_columns: tuple[str, ...]
    demographic_columns: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LabelValue:
    """One recorded label: the raw code, its verified meaning (or None)."""

    name: str
    code: int | str
    meaning: str | None              # None = undocumented code — never guessed
    source: str                      # where it was read from ("npz:…", "sidecar:…")


@runtime_checkable
class DatasetAdapter(Protocol):
    """Everything the platform may ask of one dataset. Refuse, don't guess.

    ``spec`` and ``capabilities`` are declared protocol members. Note that
    ``isinstance`` against a runtime-checkable protocol proves presence of
    the methods (and these attributes), not the *value* contract: adapters
    claiming v2 support should set ``capabilities`` to
    :func:`validate_capabilities` output (a non-empty ``frozenset[str]``
    drawn from :data:`KNOWN_CAPABILITIES`).
    """

    spec: DatasetSpec
    capabilities: frozenset[str]

    def discover(self, root: Path) -> Discovery:
        """Locate splits/annotations/images from published artefacts only."""
        ...

    def resolve_splits(self, root: Path) -> SplitResolution:
        """Authoritative split artefact (D28 rules) and join column (U4)."""
        ...

    def annotation_columns(self) -> AnnotationContract:
        """Which columns exist, which join, which are labels/demographics."""
        ...

    def load_records(self, root: Path, *, allow_val: bool = True) -> list[ImageRecord]:
        """Canonical rows from the dataset's annotation file."""
        ...

    def read_image(self, path: Path) -> object:
        """Container decode — injected application-layer reader."""
        ...

    def read_metadata(self, path: Path) -> object:
        """Canonical metadata decode — injected application-layer decoder."""
        ...

    def read_label(self, path: Path, label: str | None = None) -> LabelValue | None:
        """Recorded label from the record's container; None = not labelled."""
        ...

    def read_sidecar_labels(
        self, path: Path, *, label: str | None = None
    ) -> dict[str, LabelValue]:
        """Recorded labels from a JSON sidecar (filename → code)."""
        ...
