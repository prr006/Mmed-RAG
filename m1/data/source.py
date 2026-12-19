"""S1 — resolving the split and the annotation join from *authoritative* artefacts.

Why this module exists
----------------------
Requirements 5 and 6 of the S1 preflight forbid two shortcuts that would be easy and
wrong: inferring the official test split from image ids, and guessing how NPZ files
map onto annotation rows. Both shortcuts produce a plausible-looking dataset that no
longer reproduces the paper's evaluation.

So the *only representable* provenances are artefacts the upstream release actually
publishes. There is no ``id_range`` case in :data:`SplitSource` and no id parameter
anywhere in :func:`resolve_split` — the wrong answer is not merely discouraged, it
cannot be expressed.

The three accepted sources, in order of preference
--------------------------------------------------
1. **Directory membership** — ``Training/``, ``Validation/``, ``Test/``. This is what
   FairCLIP's own dataloader uses [V: ``src/fundus_dataloader.py`` builds
   ``os.path.join(dataset_dir, 'Training')`` and lists ``*.npz`` inside it], so a
   file's split is decided by where it physically lives.
2. **``split_files.csv``** — the README states this file "details the division of
   data into training, validation, and testing sets" [V].
3. **A split column in ``data_summary.csv``** — accepted only if one of a small,
   fixed set of column names is present *verbatim*.

Anything else raises :class:`SplitUnresolved`, which is what produces the D28
escalation and halts S1.

The annotation join
-------------------
FairCLIP joins notes by ``filename``: ``summary_file.loc[summary_file['filename'] ==
self.files[idx]]`` [V]. The candidate names below are matched exactly (case-folded);
a near-miss is **escalated rather than mapped**, because a wrong join silently pairs
each image with another patient's note.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal, Mapping, Sequence

from m1 import config
from m1.data.schema import M1Error


class SourceError(M1Error):
    """The dataset layout cannot be resolved from an authoritative artefact."""


class SplitUnresolved(SourceError):
    """No authoritative split source is present — D28: escalate and halt."""


class JoinUnresolved(SourceError):
    """No authoritative NPZ -> annotation key is present."""


#: Directory names published by the release, mapped to canonical split names.
SPLIT_DIRECTORIES: Mapping[str, str] = {
    "training": config.TRAIN,
    "validation": config.VAL,
    "test": config.TEST,
}

#: Column names accepted as a split declaration, matched case-folded and exactly.
SPLIT_COLUMN_CANDIDATES: tuple[str, ...] = ("use", "split", "subset", "set", "partition")

#: Column names accepted as the NPZ -> annotation key. ``filename`` is the one
#: FairCLIP itself uses [V]; the others are accepted only because they are exact.
JOIN_COLUMN_CANDIDATES: tuple[str, ...] = ("filename", "file", "npz", "npz_name")

#: Provenances that may be asserted. Exhaustive by construction.
SplitSource = Literal["directories", "split_files", "data_summary_column"]
_ALLOWED_SOURCES: frozenset[str] = frozenset({"directories", "split_files", "data_summary_column"})


@dataclass(frozen=True, slots=True)
class SplitEvidence:
    """Where the split came from, and what was seen."""

    source: SplitSource
    detail: str
    counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source not in _ALLOWED_SOURCES:
            raise SourceError(
                f"split provenance {self.source!r} is not an authoritative artefact; "
                f"allowed: {sorted(_ALLOWED_SOURCES)} (id ranges are never allowed, D01/D28)"
            )
        unknown = set(self.counts) - {config.TRAIN, config.VAL, config.TEST}
        if unknown:
            raise SourceError(f"counts name unexpected splits: {sorted(unknown)}")

    def summary(self) -> str:
        parts = ", ".join(f"{k}:{v}" for k, v in sorted(self.counts.items()))
        return f"{self.source} ({self.detail})" + (f" [{parts}]" if parts else "")


def _fold(names: Iterable[str]) -> dict[str, str]:
    return {str(name).strip().lower(): str(name) for name in names}


def match_split_directories(names: Sequence[str]) -> dict[str, str]:
    """Canonical split -> the actual directory name, for directories present."""
    folded = _fold(names)
    return {
        canonical: folded[expected]
        for expected, canonical in SPLIT_DIRECTORIES.items()
        if expected in folded
    }


def detect_split_column(header: Sequence[str]) -> str | None:
    """The split column, matched exactly (case-folded). ``id`` is never a candidate."""
    folded = {str(name).strip().lower(): str(name) for name in header}
    for candidate in SPLIT_COLUMN_CANDIDATES:
        if candidate in folded:
            return folded[candidate]
    return None


def detect_join_column(header: Sequence[str]) -> str | None:
    """The NPZ -> annotation key, matched exactly (case-folded)."""
    folded = {str(name).strip().lower(): str(name) for name in header}
    for candidate in JOIN_COLUMN_CANDIDATES:
        if candidate in folded:
            return folded[candidate]
    return None


def resolve_split(
    *,
    directory_names: Sequence[str] | None = None,
    csv_header: Sequence[str] | None = None,
    split_file_rows: int | None = None,
    counts: Mapping[str, int] | None = None,
) -> SplitEvidence:
    """Decide the split from published artefacts, or refuse (D28).

    Deliberately takes **no ids**: the function signature is the guarantee that this
    cannot start guessing from filename arithmetic.
    """
    directories = match_split_directories(directory_names or ())
    if len(directories) == len(SPLIT_DIRECTORIES):
        return SplitEvidence(
            source="directories",
            detail=", ".join(sorted(directories.values())),
            counts=dict(counts or {}),
        )

    if split_file_rows is not None and split_file_rows > 0:
        return SplitEvidence(
            source="split_files",
            detail=f"split_files.csv with {split_file_rows} rows",
            counts=dict(counts or {}),
        )

    column = detect_split_column(csv_header or ())
    if column is not None:
        return SplitEvidence(
            source="data_summary_column",
            detail=f"data_summary.csv column {column!r}",
            counts=dict(counts or {}),
        )

    seen = sorted(match_split_directories(directory_names or ()).values())
    raise SplitUnresolved(
        "no authoritative split source (D28). Expected one of: "
        f"directories {sorted(SPLIT_DIRECTORIES)} (found {seen or 'none'}), "
        f"split_files.csv, or a column named one of {list(SPLIT_COLUMN_CANDIDATES)} "
        f"in data_summary.csv. Halt S1 and write audit/split_escalation.md."
    )


def resolve_join_column(header: Sequence[str]) -> str:
    """The annotation key, or an escalation naming what was actually there."""
    column = detect_join_column(header)
    if column is not None:
        return column
    raise JoinUnresolved(
        "no authoritative NPZ -> annotation key. Expected one of "
        f"{list(JOIN_COLUMN_CANDIDATES)}; found {list(header)}. Refusing to derive the "
        "mapping from filename arithmetic — a wrong join pairs each image with another "
        "patient's note. Confirm the correct column with the dataset owner before S1."
    )


# --------------------------------------------------------------------------- #
# D28 escalation document
# --------------------------------------------------------------------------- #
def render_escalation(
    *,
    dataset_root: str,
    directory_names: Sequence[str] = (),
    csv_header: Sequence[str] = (),
    split_file_present: bool = False,
    notes: Sequence[str] = (),
) -> str:
    """The D28 escalation body, generated from what was actually observed."""
    seen_dirs = sorted(match_split_directories(directory_names).values()) or ["(none)"]
    seen_header = list(csv_header) or ["(no CSV header read)"]
    lines = [
        "# S1 split escalation — HALT",
        "",
        "**Status: S1 is halted. No embedding, no retrieval result, and no metric may be",
        "produced until this is resolved.** (D28, decision record §4.2.)",
        "",
        "## What was checked",
        "",
        f"* Dataset root: `{dataset_root}`",
        f"* Split directories found: {', '.join(seen_dirs)}",
        f"* Expected: {', '.join(sorted(name.title() for name in SPLIT_DIRECTORIES))} "
        f"(canonical {list(SPLIT_DIRECTORIES.values())})",
        f"* `split_files.csv` present: **{split_file_present}**",
        f"* `data_summary.csv` header: {seen_header}",
        f"* Split columns accepted: {list(SPLIT_COLUMN_CANDIDATES)} — "
        "matched exactly, case-folded",
        "",
        "## What is explicitly *not* being done",
        "",
        "* No split is inferred from image ids or from the observed id ranges "
        "(1–7000 / 7001–8000 / 8001–10000). Those ranges were an *observation about the",
        "  released annotation files*, never a rule.",
        "* No NPZ file is mapped to an annotation row by arithmetic on its filename.",
        "",
        "## What is needed to unblock",
        "",
        "1. Confirm which artefact defines the official 7,000 / 1,000 / 2,000 division.",
        "2. If it is a column, name it — a rename or a one-line mapping is then added to",
        "   `m1/data/source.py` deliberately, with the reason recorded.",
        "3. Re-run `make m1-preflight`; S1 proceeds only on a green split gate.",
        "",
        "## Evidence",
        "",
    ]
    lines.extend(f"* {note}" for note in notes or ["(none recorded)"])
    lines.append("")
    return "\n".join(lines)
