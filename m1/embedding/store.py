"""Row access over a validated embedding artefact, with split guards (S4.0).

The payload is a single file holding all 10,000 rows (U5, verified layout), so the
reserved validation split is physically in memory once the file is read. D03 is
therefore enforced at *selection*: no method here will hand back a validation row,
and :meth:`EmbeddingStore.split_view` raises :class:`SplitForbidden` — a
:class:`config.ConfigError` subclass, so the existing D03 contract is preserved —
while still distinguishing "present but forbidden" from "absent".

Bulk reads need numpy; without it they raise :class:`NumpyRequired` rather than
degrade to boxed floats. Single-row reads always work (``struct``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from m1 import config
from m1.data.schema import M1Error
from m1.dataset.fairvlmed import FAIRVLMED
from m1.dataset.spec import EmbeddingSpec
from m1.embedding.alignment import Records
from m1.embedding.artifacts import ArtifactInfo, NumpyRequired, _numpy, row_values


class StoreError(M1Error):
    """The store cannot serve the request it was given."""


class SplitForbidden(StoreError, config.ConfigError):
    """The split exists in the payload but is reserved (D03/K11): present, never usable."""


class SplitAbsent(StoreError):
    """The split does not appear in the records at all — missing, not forbidden."""


class MissingRecord(StoreError):
    """No row is recorded for the filename asked for."""


@dataclass(frozen=True, slots=True)
class SplitView:
    """The rows of one permitted split."""

    split: str
    filenames: tuple[str, ...]
    rows: tuple[int, ...]
    ids: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.filenames)


@dataclass
class EmbeddingStore:
    """A validated artefact plus the records that give its rows meaning."""

    artifact: ArtifactInfo
    records: Records
    #: The embedding binding this payload must satisfy. Defaults to the
    #: FairVLMed spec; inject another spec to validate another dataset's
    #: payload without touching global configuration.
    embedding: EmbeddingSpec = FAIRVLMED.embedding
    _split_index: dict[str, tuple[int, ...]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.artifact.dim != self.embedding.dim:
            raise StoreError(
                f"{self.artifact.role}: dim {self.artifact.dim} != EMBED_DIM "
                f"{self.embedding.dim} (K16)"
            )
        if self.artifact.count != self.records.count:
            raise StoreError(
                f"{self.artifact.role}: {self.artifact.count} rows vs "
                f"{self.records.count} embedding records"
            )
        index: dict[str, tuple[int, ...]] = {}
        for entry in self.records.entries:
            index[entry.split] = index.get(entry.split, ()) + (entry.row,)
        self._split_index = index

    # ------------------------------------------------------------------ splits
    def split_counts(self) -> dict[str, int]:
        return {split: len(rows) for split, rows in self._split_index.items()}

    def split_view(self, split: str) -> SplitView:
        """Rows of a permitted split; the reserved split raises even though it exists."""
        canonical = config.resolve_split(split)
        if canonical in config.RESERVED_SPLITS:
            present = len(self._split_index.get(canonical, ()))
            raise SplitForbidden(
                f"split {canonical!r} is present in the payload ({present} rows) but forbidden "
                "by D03/K11 — it is forbidden, not missing, and no code path may return it"
            )
        rows = self._split_index.get(canonical)
        if rows is None:
            raise SplitAbsent(
                f"split {canonical!r} does not appear in the embedding records — missing, "
                "not forbidden"
            )
        entries = [self.records.entries[row] for row in rows]
        return SplitView(
            split=canonical,
            filenames=tuple(e.filename for e in entries),
            rows=tuple(e.row for e in entries),
            ids=tuple(e.row for e in entries),
        )

    def forbidden_present(self) -> dict[str, int]:
        """Reserved splits that exist — the U4 'present but forbidden' report."""
        counts = self.split_counts()
        return {s: counts[s] for s in counts if s in config.RESERVED_SPLITS}

    # -------------------------------------------------------------------- rows
    def row_of(self, filename: str) -> int:
        try:
            return self.records.row_of(filename)
        except Exception as exc:  # noqa: BLE001 - re-raised with the store's own type
            raise MissingRecord(str(exc)) from None

    def row_values(self, row: int) -> tuple[float, ...]:
        return row_values(self.artifact, int(row))

    def matrix(self, filenames: Sequence[str]) -> object:
        """Bulk float64 matrix for the given filenames (requires numpy)."""
        numpy = _numpy()
        if numpy is None:
            raise NumpyRequired(
                f"bulk read of {len(filenames)} rows needs numpy; single rows are available "
                "through row_values()"
            )
        rows = [self.row_of(name) for name in filenames]
        load = numpy.load(self.artifact.path)  # pragma: no cover - numpy-only path
        return load[numpy.asarray(rows, dtype="int64")].astype("float64", copy=False)
