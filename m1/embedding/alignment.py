"""Filename-based alignment between annotations and embedding rows (S4.0).

The contract (S2, U4) is deliberately narrow:

* join **strictly by ``filename``** — CSV row order is never consulted for position;
* row position comes **only** from the embedding-records file;
* duplicates, missing rows and extra rows are fatal, each with its own error kind;
* the CSV ``use`` column and the record ``split`` field must agree, and neither is
  allowed to win silently;
* nothing may infer a split from a filename range or an id interval — no function
  in this module accepts an id, a start, or an end.

``SplitAbsent`` versus ``SplitForbidden`` is the U4 distinction: a split that the
records do not contain is *missing*; the reserved validation split is *present but
forbidden*, and confusing the two would either hide a leak or raise a false alarm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from m1 import config
from m1.data.schema import M1Error


class AlignmentError(M1Error):
    """Annotation and embedding records do not reconcile.

    ``kind`` is one of ``duplicate_csv``, ``duplicate_records``, ``missing_record``,
    ``extra_record``, ``split_mismatch``, ``unknown_use``, ``bad_field`` — asserted
    individually by the G-RETR group B tests so a failure names its own cause.
    """

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True, slots=True)
class RecordEntry:
    """One embedding record: the filename it belongs to, its split, and its row."""

    filename: str
    split: str
    row: int


@dataclass(frozen=True, slots=True)
class Records:
    """The embedding-records file, parsed and self-consistent."""

    entries: tuple[RecordEntry, ...]

    @property
    def count(self) -> int:
        return len(self.entries)

    def row_of(self, filename: str) -> int:
        for entry in self.entries:
            if entry.filename == filename:
                return entry.row
        raise AlignmentError("missing_record", f"no embedding row for filename {filename!r}")

    def split_of(self, filename: str) -> str:
        return self.entries[self.row_of(filename)].split

    def filenames(self) -> tuple[str, ...]:
        return tuple(entry.filename for entry in self.entries)

    def of_split(self, split: str) -> tuple[RecordEntry, ...]:
        canonical = config.resolve_split(split)
        return tuple(entry for entry in self.entries if entry.split == canonical)


def parse_records(rows: Sequence[Mapping[str, object]]) -> Records:
    """Build :class:`Records` from ``{"filename", "split", ...}`` mappings in file order."""
    entries: list[RecordEntry] = []
    seen: set[str] = set()
    for position, raw in enumerate(rows):
        filename = raw.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            raise AlignmentError("bad_field", f"record {position} has no usable filename")
        if filename in seen:
            raise AlignmentError(
                "duplicate_records", f"duplicate filename {filename!r} in the embedding records"
            )
        seen.add(filename)
        split_raw = raw.get("split")
        if not isinstance(split_raw, str):
            raise AlignmentError("bad_field", f"record {filename!r} has no split")
        try:
            split = config.resolve_split(split_raw)
        except config.ConfigError:
            raise AlignmentError(
                "unknown_use", f"record {filename!r} carries unknown split {split_raw!r}"
            ) from None
        explicit_row = raw.get("row")
        row = position if explicit_row is None else int(explicit_row)  # type: ignore[arg-type]
        if row != position:
            raise AlignmentError(
                "bad_field",
                f"record {filename!r} declares row {row} at position {position}; "
                "row order must come from the file, not from a field",
            )
        entries.append(RecordEntry(filename=filename, split=split, row=row))
    return Records(entries=tuple(entries))


@dataclass(frozen=True, slots=True)
class Alignment:
    """A reconciled view of the annotations and the embedding records."""

    records: Records
    csv_order: tuple[str, ...]

    @property
    def count(self) -> int:
        return self.records.count

    def row_of(self, filename: str) -> int:
        return self.records.row_of(filename)

    def split_of(self, filename: str) -> str:
        return self.records.split_of(filename)

    def filenames_of(self, split: str) -> tuple[str, ...]:
        return tuple(entry.filename for entry in self.records.of_split(split))

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for entry in self.records.entries:
            out[entry.split] = out.get(entry.split, 0) + 1
        return out


def build_alignment(
    csv_rows: Sequence[Mapping[str, object]],
    records: Records,
    *,
    use_key: str = "use",
    filename_key: str = "filename",
) -> Alignment:
    """Reconcile the annotation CSV against the embedding records, by filename only."""
    order: list[str] = []
    seen: set[str] = set()
    use_by_filename: dict[str, str] = {}
    for position, row in enumerate(csv_rows):
        filename = row.get(filename_key)
        if not isinstance(filename, str) or not filename.strip():
            raise AlignmentError("bad_field", f"CSV row {position} has no usable filename")
        if filename in seen:
            raise AlignmentError("duplicate_csv", f"duplicate filename {filename!r} in the CSV")
        seen.add(filename)
        order.append(filename)
        raw_use = row.get(use_key)
        if not isinstance(raw_use, str):
            raise AlignmentError("bad_field", f"CSV row {filename!r} has no {use_key!r} value")
        try:
            use_by_filename[filename] = config.resolve_split(raw_use)
        except config.ConfigError:
            raise AlignmentError(
                "unknown_use",
                f"CSV row {filename!r} carries unknown {use_key} {raw_use!r}; "
                "an unrecognised value never defaults to train",
            ) from None

    record_names = set(records.filenames())
    for filename in order:
        if filename not in record_names:
            raise AlignmentError(
                "missing_record",
                f"CSV filename {filename!r} has no embedding record ({len(csv_rows)} CSV rows "
                f"vs {records.count} records) — the row would be silently dropped from any "
                "denominator",
            )
    for filename in records.filenames():
        if filename not in seen:
            raise AlignmentError(
                "extra_record",
                f"embedding record {filename!r} has no CSV row ({records.count} records vs "
                f"{len(csv_rows)} CSV rows) — its split and text are unknown",
            )

    for filename in order:
        use = use_by_filename[filename]
        recorded = records.split_of(filename)
        if use != recorded:
            raise AlignmentError(
                "split_mismatch",
                f"{filename!r}: CSV use resolves to {use!r} but the record says {recorded!r}; "
                "neither source is allowed to win silently",
            )

    return Alignment(records=records, csv_order=tuple(order))


def assert_subset_of(
    subset: Iterable[str], parent: Iterable[str], *, context: str = "subset"
) -> None:
    """Require every name in ``subset`` to appear in ``parent`` (strict membership)."""
    parent_set = set(parent)
    unknown = sorted(set(subset) - parent_set)
    if unknown:
        raise AlignmentError(
            "missing_record",
            f"{context}: {len(unknown)} name(s) not in the parent split, e.g. {unknown[:3]}",
        )


def forbidden_and_present(records: Records) -> dict[str, int]:
    """Reserved splits that exist in the records — present, and therefore forbidden."""
    counts = {}
    for entry in records.entries:
        if entry.split in config.RESERVED_SPLITS:
            counts[entry.split] = counts.get(entry.split, 0) + 1
    return counts
