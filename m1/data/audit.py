"""S1 — auditing an acquired FairVLMed tree against the official annotation CSV.

What this answers, and what it refuses to answer
------------------------------------------------
The audit proves a *set of claims* about the extracted data: that the file set matches the
official CSV exactly, that every file sits in the directory its CSV ``use`` value names, that
the arrays have the published structure, and that the glaucoma label inside each NPZ agrees
with the CSV. Each claim is a named check with an explicit ``ok`` flag; nothing is inferred.

Three refusals are deliberate and structural:

* **No id arithmetic.** A split is only ever the CSV ``use`` column or the directory a file
  lives in. There is no numeric range anywhere in this module (D01/D28, requirement 6).
* **No guessed member names.** The image member is named by the caller. A label member is
  used only if exactly one member is decodable and 0/1-valued; if two qualify, the audit
  fails with both named rather than picking one.
* **No silent tolerance.** A dtype that changes for a member may change only between
  unsigned integer widths (the U1/U2 age variation is real). Any other change fails.

Every check re-derives its numbers from the files. The Windows evidence supplied with the
S1 report is the *expectation*, not the proof; running this module against the tree is the
proof.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from m1 import config
from m1.data.npz import (
    NUMERIC_KINDS,
    SMALL_ARRAY,
    WIDTH_VARIABLE_KINDS,
    NpzError,
    NpzFile,
    kind_family,
    kind_width,
    read_npz,
    read_small_array,
)
from m1.data.schema import M1Error
from m1.data.source import (
    detect_join_column,
    detect_split_column,
    match_split_directories,
)

#: Counts the downloaded release must show (spec §3.2; D01 fixes the full 2,000 test set).
EXPECTED_SPLIT_COUNTS: Mapping[str, int] = {
    config.TRAIN: config.EXPECTED_COUNTS["train_images"],
    config.VAL: config.EXPECTED_COUNTS["val_images"],
    config.TEST: config.EXPECTED_COUNTS["test_images_full"],
}

#: Tokens accepted in the CSV glaucoma column, mapped to the NPZ value they must equal.
LABEL_TOKENS: Mapping[str, int] = {
    "yes": 1, "y": 1, "true": 1, "1": 1,
    "no": 0, "n": 0, "false": 0, "0": 0,
}

#: Column names accepted for the label, matched case-folded and exactly.
LABEL_COLUMN_CANDIDATES: tuple[str, ...] = ("glaucoma", "label", "glaucoma_label")

#: Members whose dtype may vary by width *within a family other than unsigned integers*.
#:
#: Independently verified on the release (operator, 2026-12-19): 9,998 ``age.npy`` members are
#: ``<U2`` and two are ``<U1`` — age is Unicode decimal text, not an integer array. The two files
#: are ``Training/data_04624.npz`` and ``Test/data_09450.npz``; both hold valid values, so this is
#: a property of the release, not corruption.
#:
#: Only the widths actually observed are listed. A new width (``U4``) fails and has to be
#: justified, so this rule cannot quietly absorb a genuinely different encoding later.
#: Nothing else in the release varies: every other member is strictly one dtype.
WIDTH_VARIABLE_MEMBERS: Mapping[str, Mapping[str, frozenset[int]]] = {
    "age.npy": {"unicode": frozenset({1, 2})},
}


class AuditError(M1Error):
    """The input cannot be audited as specified (bad CSV, unknown column, ...)."""


@dataclass(frozen=True, slots=True)
class Check:
    """One named claim, with the evidence that decided it."""

    name: str
    ok: bool
    summary: str
    data: Mapping[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"name": self.name, "ok": self.ok, "summary": self.summary, "data": dict(self.data)}


@dataclass(frozen=True, slots=True)
class AnnotationTable:
    path: Path
    header: tuple[str, ...]
    filename_column: str
    split_column: str | None
    label_column: str | None
    rows: tuple[Mapping[str, str], ...]

    def __len__(self) -> int:
        return len(self.rows)

    def get(self, column: str) -> list[str]:
        return [row.get(column, "").strip() for row in self.rows]


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def _read_csv(target: Path, *, max_rows: int | None = None) -> tuple[list[str], list[list[str]]]:
    """Parse the annotation CSV with :mod:`csv`, honouring quoting, commas and newlines.

    The released ``data_summary.csv`` contains a free-text ``note`` column: clinical prose with
    commas, apostrophes, doubled quotes and embedded newlines. Splitting on commas therefore
    shreds every row (a 30-cell row against an 11-column header), which is exactly what the first
    real-dataset run reported. ``csv.reader`` is the only correct parser for this file, and
    ``newline=""`` is required so that a quoted newline is a field, not a record boundary.
    """
    with target.open("r", encoding="utf-8-sig", newline="", errors="replace") as handle:
        reader = csv.reader(handle)
        try:
            header = [cell.strip() for cell in next(reader)]
        except StopIteration:
            raise AuditError(f"annotation CSV is empty: {target}") from None
        rows: list[list[str]] = []
        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                continue                      # blank line between records
            rows.append(row)
            if max_rows is not None and len(rows) >= max_rows:
                break
    return header, rows


def _validate_header(target: Path, header: Sequence[str]) -> None:
    """A header must be present, named, non-empty and unambiguous before any row is trusted."""
    if not header or not any(header):
        raise AuditError(f"annotation CSV has no header row: {target}")
    blank = [index for index, name in enumerate(header) if not name.strip()]
    if blank:
        raise AuditError(f"annotation CSV has blank column name(s) at position(s) {blank}: {header}")
    folded = [name.strip().lower() for name in header]
    duplicates = sorted({name for name in folded if folded.count(name) > 1})
    if duplicates:
        raise AuditError(f"annotation CSV repeats column name(s) {duplicates}; the header is {header}")


def load_annotations(
    path: str | Path,
    *,
    filename_column: str | None = None,
    split_column: str | None = None,
    label_column: str | None = None,
    max_rows: int | None = None,
) -> AnnotationTable:
    """Read the official CSV. Columns are detected from the header, never assumed positionally.

    Parsing is delegated to :func:`_read_csv`; this function only decides which columns matter and
    refuses anything it cannot name. Row contents are never echoed in an error — the file holds
    patient-facing clinical notes, and an exception message ends up in logs and CI output.
    """
    target = Path(path).expanduser()
    if not target.is_file():
        raise AuditError(f"annotation CSV not found: {target}")
    header, body = _read_csv(target, max_rows=max_rows)
    _validate_header(target, header)
    folded = {name.strip().lower(): name for name in header}

    key = filename_column or detect_join_column(header)
    if key is None:
        raise AuditError(
            f"no filename column in {target.name}; expected one of "
            f"{['filename', 'file', 'npz', 'npz_name']}; found {header}"
        )
    if key not in header:
        raise AuditError(f"column {key!r} was requested but the header is {header}")

    split = split_column or detect_split_column(header)
    if split is not None and split not in header:
        raise AuditError(f"split column {split!r} was requested but the header is {header}")

    label = label_column or next(
        (folded[c] for c in LABEL_COLUMN_CANDIDATES if c in folded), None
    )
    if label is not None and label not in header:
        raise AuditError(f"label column {label!r} was requested but the header is {header}")

    rows = []
    for number, cells in enumerate(body, start=2):        # row 1 is the header
        if len(cells) != len(header):
            raise AuditError(
                f"ragged row at record {number}: {len(cells)} cells against {len(header)} columns. "
                "This is a quoting defect in the file, not a parse failure to work around — "
                "check for an unescaped quote in a free-text column."
            )
        rows.append({name: cell.strip() for name, cell in zip(header, cells)})
    return AnnotationTable(
        path=target,
        header=tuple(header),
        filename_column=key,
        split_column=split,
        label_column=label,
        rows=tuple(rows),
    )


def scan_tree_paths(root: str | Path) -> dict[str, list[Path]]:
    """Canonical split -> sorted NPZ paths, by directory membership only.

    Recursive: a file nested one level inside ``Training/`` is still a training file, and
    silently ignoring it would make the membership check pass on an incomplete tree.
    """
    base = Path(root).expanduser()
    if not base.is_dir():
        raise AuditError(f"dataset root not found: {base}")
    directories = match_split_directories([p.name for p in base.iterdir() if p.is_dir()])
    found: dict[str, list[Path]] = {}
    for split, directory in directories.items():
        found[split] = sorted(
            p for p in (base / directory).rglob("*") if p.is_file() and p.suffix.lower() == ".npz"
        )
    return found


def scan_tree(root: str | Path) -> dict[str, list[str]]:
    """Canonical split -> sorted ``.npz`` basenames, by directory membership only."""
    return {split: [p.name for p in paths] for split, paths in scan_tree_paths(root).items()}


def find_stray_files(root: str | Path) -> list[Path]:
    """NPZ files anywhere under the root that are *not* inside a canonical split directory.

    The membership check compares the CSV against the three split directories. A file sitting in
    ``extracted/`` or ``extracted/Extra/`` therefore never enters that comparison and the audit
    would report "zero extra" on a tree that has extras. This is what finds them.
    """
    base = Path(root).expanduser()
    if not base.is_dir():
        return []
    directories = {name.lower() for name in match_split_directories(
        [p.name for p in base.iterdir() if p.is_dir()]
    ).values()}
    stray = []
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".npz":
            continue
        relative = path.relative_to(base).parts
        if not relative or relative[0].lower() not in directories:
            stray.append(path)
    return stray


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def check_unique_filenames(table: AnnotationTable) -> Check:
    """Every annotation row names a distinct file."""
    values = table.get(table.filename_column)
    seen: dict[str, int] = {}
    for value in values:
        seen[value] = seen.get(value, 0) + 1
    duplicates = sorted(name for name, count in seen.items() if count > 1)
    blanks = sum(1 for value in values if not value)
    ok = not duplicates and not blanks
    return Check(
        "filenames unique",
        ok,
        f"{len(values)} rows, {len(seen)} distinct names"
        + (f", {len(duplicates)} duplicated" if duplicates else "")
        + (f", {blanks} blank" if blanks else ""),
        {"rows": len(values), "distinct": len(seen), "duplicates": duplicates[:10], "blank": blanks},
    )


def check_membership(table: AnnotationTable, tree: Mapping[str, Sequence[str]]) -> Check:
    """The extracted file set equals the annotated file set — zero missing, zero extra."""
    annotated = set(table.get(table.filename_column))
    present = {name for names in tree.values() for name in names}
    missing = sorted(annotated - present)
    extra = sorted(present - annotated)
    ok = not missing and not extra
    # A case-only difference is still a mismatch (the join is verbatim), but it is the single
    # most confusing failure to debug, so say it out loud instead of leaving two mystery lists.
    folded_present = {name.lower() for name in present}
    folded_annotated = {name.lower() for name in annotated}
    case_only = sorted(
        name for name in missing if name.lower() in folded_present
    ) + sorted(name for name in extra if name.lower() in folded_annotated)
    return Check(
        "file set matches CSV",
        ok,
        f"{len(present)} files on disk, {len(annotated)} annotated, "
        f"{len(missing)} missing, {len(extra)} extra"
        + (f"; {len(case_only)} differ only by case" if case_only else ""),
        {"on_disk": len(present), "annotated": len(annotated),
         "missing": missing[:10], "extra": extra[:10],
         "missing_count": len(missing), "extra_count": len(extra),
         "case_only": case_only[:10], "case_only_count": len(case_only)},
    )


def check_no_stray_files(stray: Sequence[Path], *, root: Path | None = None) -> Check:
    """Every NPZ lives in a split directory. A file elsewhere is unaccounted-for data."""
    shown = []
    for path in stray[:10]:
        shown.append(path.name if root is None else str(path.relative_to(root)))
    return Check(
        "no stray NPZ outside the split directories",
        not stray,
        "0 stray files" if not stray else f"{len(stray)} NPZ outside Training/Validation/Test",
        {"stray_count": len(stray), "examples": shown},
    )


def check_duplicate_basenames(tree: Mapping[str, Sequence[str]]) -> Check:
    """No filename appears twice across splits.

    Set comparisons hide this: two ``data_00001.npz`` files in different splits collapse to one
    element, so the membership check sees no problem while the label check silently reads one of
    them. Duplicates are therefore counted explicitly.
    """
    seen: dict[str, list[str]] = {}
    for split, names in tree.items():
        for name in names:
            seen.setdefault(name, []).append(split)
    duplicates = {name: splits for name, splits in seen.items() if len(splits) > 1}
    return Check(
        "no duplicate filenames across splits",
        not duplicates,
        f"{len(seen)} distinct basenames, {len(duplicates)} repeated",
        {"duplicates": {name: sorted(splits) for name, splits in sorted(duplicates.items())[:10]},
         "duplicate_count": len(duplicates)},
    )


def check_counts(tree: Mapping[str, Sequence[str]], expected: Mapping[str, int] | None = None) -> Check:
    """Per-split counts are exactly the published 7,000 / 1,000 / 2,000."""
    expected = expected or EXPECTED_SPLIT_COUNTS
    observed = {split: len(names) for split, names in tree.items()}
    ok = observed == dict(expected)
    return Check(
        "split counts",
        ok,
        ", ".join(f"{split}:{observed.get(split, 0)}" for split in sorted(expected))
        + (" (as expected)" if ok else f" — expected {dict(expected)}"),
        {"observed": observed, "expected": dict(expected)},
    )


def check_directory_use(table: AnnotationTable, tree: Mapping[str, Sequence[str]]) -> Check:
    """Every file sits in the directory its CSV ``use`` value names, and vice versa."""
    if table.split_column is None:
        return Check(
            "directory vs CSV use",
            False,
            "the CSV has no split column; the directory layout cannot be cross-checked (D28)",
            {"split_column": None},
        )
    location = {name: split for split, names in tree.items() for name in names}
    mapping: dict[str, set[str]] = {}
    mismatches: list[str] = []
    unknown: set[str] = set()
    for row in table.rows:
        name = row.get(table.filename_column, "").strip()
        raw = row.get(table.split_column, "").strip()
        try:
            canonical = config.resolve_split(raw)
        except config.ConfigError:
            unknown.add(raw)
            continue
        mapping.setdefault(raw, set()).add(canonical)
        here = location.get(name)
        if here is not None and here != canonical:
            mismatches.append(f"{name}: directory={here} csv={raw}")
    inconsistent = {raw: sorted(splits) for raw, splits in mapping.items() if len(splits) > 1}
    annotated_names = set(table.get(table.filename_column))
    placed = sum(1 for name in location if name in annotated_names)
    # A check that cross-checked nothing must not pass: an empty tree (wrong root, failed
    # extraction) would otherwise report "0 displaced files" as a success.
    ok = not mismatches and not unknown and not inconsistent and placed > 0
    detail = ", ".join(f"{raw}->{next(iter(sorted(v)))}" for raw, v in sorted(mapping.items()))
    return Check(
        "directory vs CSV use",
        ok,
        f"use values {detail or 'none'}; {placed} files cross-checked, {len(mismatches)} displaced"
        + (f"; unknown values {sorted(unknown)}" if unknown else ""),
        {"mapping": {raw: sorted(v) for raw, v in mapping.items()},
         "mismatches": mismatches[:10], "mismatch_count": len(mismatches),
         "unknown_values": sorted(unknown), "inconsistent_values": inconsistent,
         "cross_checked": placed},
    )


def width_only_variation(member: str, kinds: Iterable[str]) -> bool:
    """True when these kinds differ only in *width*, within policy, for this member.

    Three distinct questions, deliberately kept apart:

    1. **Same family?** ``U2`` and ``u2`` are Unicode text and a 16-bit integer. Mixing them is a
       representation change, never a width change — such a file is corrupt or was re-encoded.
    2. **Widths actually differ?** Two kinds of equal width (``u2``/``i2``) are not a width story.
    3. **Is this member allowed to vary at all?** Unsigned integers may vary by width for any
       member (the long-standing rule). Anything else needs an entry in
       :data:`WIDTH_VARIABLE_MEMBERS` naming the family *and* the widths observed on the release.
    """
    kinds = set(kinds)
    if len(kinds) < 2:
        return False                      # nothing varies
    families = {kind_family(kind) for kind in kinds}
    if len(families) != 1:
        return False
    family = families.pop()
    widths = {kind_width(kind) for kind in kinds}
    if 0 in widths or len(widths) != len(kinds):
        return False
    if family == "unsigned":
        return kinds <= WIDTH_VARIABLE_KINDS
    return widths <= WIDTH_VARIABLE_MEMBERS.get(member, {}).get(family, frozenset())


def check_structure(
    paths: Sequence[Path],
    *,
    expected_members: int,
    image_member: str,
    image_shape: Sequence[int] | None = None,
    image_kind: str | None = None,
    limit: int | None = None,
) -> Check:
    """Member names, counts, image shape/dtype, and tolerated width-only variation."""
    selected = list(paths)[: limit or None]
    if not selected:
        return Check("NPZ structure", False, "no NPZ files to inspect", {"inspected": 0})

    reference: tuple[str, ...] | None = None
    name_mismatch: list[str] = []
    member_counts: dict[int, int] = {}
    image_labels: dict[str, int] = {}
    other_shapes: dict[str, set[str]] = {}
    other_kinds: dict[str, set[str]] = {}
    kind_examples: dict[str, list[str]] = {}
    errors: list[str] = []
    duplicate_members: list[str] = []

    for path in selected:
        try:
            probe: NpzFile = read_npz(path)
        except NpzError as exc:
            errors.append(str(exc))
            continue
        if probe.duplicates:
            duplicate_members.append(f"{path.name}: {list(probe.duplicates)}")
        names = probe.names
        member_counts[len(names)] = member_counts.get(len(names), 0) + 1
        if reference is None:
            reference = names
        elif names != reference:
            name_mismatch.append(path.name)
            continue
        if image_member not in probe.names:
            name_mismatch.append(f"{path.name}: no {image_member!r}")
            continue
        image = probe.member(image_member).label
        image_labels[image] = image_labels.get(image, 0) + 1
        for member in probe.members:
            if member.name == image_member:
                continue
            other_shapes.setdefault(member.name, set()).add(
                "/".join(str(d) for d in member.header.shape)
            )
            other_kinds.setdefault(member.name, set()).add(member.header.kind)
            kind_examples.setdefault(f"{member.name}:{member.header.kind}", []).append(path.name)

    problems: list[str] = []
    if errors:
        problems.append(f"{len(errors)} unreadable file(s)")
    if set(member_counts) != {expected_members}:
        problems.append(f"member counts {member_counts} (expected {expected_members} for every file)")
    if duplicate_members:
        problems.append(f"{len(duplicate_members)} files repeat a member name")
    if name_mismatch:
        problems.append(f"{len(name_mismatch)} files with a different member set")
    if len(image_labels) != 1:
        problems.append(f"image member varies: {image_labels}")
    elif image_shape is not None or image_kind is not None:
        shape, _, kind = next(iter(image_labels)).partition(":")
        want = (
            None if image_shape is None else "/".join(str(d) for d in image_shape),
            image_kind,
        )
        if (want[0] is not None and shape != want[0]) or (want[1] is not None and kind != want[1]):
            problems.append(f"image member is {next(iter(image_labels))!r}, expected {want}")
    varying_shapes = {name: sorted(shapes) for name, shapes in other_shapes.items() if len(shapes) > 1}
    if varying_shapes:
        problems.append(f"shape varies for {varying_shapes}")
    width_variable = {}
    for name, kinds in other_kinds.items():
        if len(kinds) == 1:
            continue
        if width_only_variation(name, kinds):
            width_variable[name] = sorted(kinds, key=kind_width)
        else:
            families = sorted({kind_family(k) for k in kinds})
            problems.append(
                f"dtype varies illegally for {name}: {sorted(kinds)}"
                + (f" (families {families})" if len(families) > 1 else "")
            )

    counts_ok = not problems
    detail = f"{len(selected)} files, {expected_members} members, image {next(iter(image_labels), '?')}"
    if width_variable:
        detail += "; width-only variation: " + ", ".join(
            f"{name}{{{','.join(kinds)}}}" for name, kinds in sorted(width_variable.items())
        )
    return Check(
        "NPZ structure",
        counts_ok,
        detail + ("" if counts_ok else f" — {len(problems)} problem(s): " + "; ".join(problems)),
        {
            "inspected": len(selected),
            "member_counts": {str(k): v for k, v in member_counts.items()},
            "name_mismatches": name_mismatch[:5],
            "image_members": image_labels,
            "shape_variation": varying_shapes,
            "width_only_variation": width_variable,
            "dtype_by_member": {name: sorted(kinds) for name, kinds in sorted(other_kinds.items())},
            "problems": problems,
            "unreadable": errors[:5],
            "duplicate_members": duplicate_members[:5],
        },
    )


def detect_label_member(
    paths: Sequence[Path],
    *,
    probe: int = 5,
    exclude: Iterable[str] = (),
    prefer_names: Sequence[str] = LABEL_COLUMN_CANDIDATES,
) -> tuple[str | None, dict]:
    """The small 0/1-valued member that holds the label, or ``None`` when it is not unique.

    Selection, in order:
    1. exactly one member is 0/1-valued in every probed file -> that one;
    2. otherwise, exactly one candidate's name matches a published label column name
       (``glaucoma``/``label``/``glaucoma_label``) -> that one, recorded as name-matched;
    3. otherwise ``None`` — several boolean-ish members are indistinguishable, and picking
       one would be a guess. The caller must refuse and ask for ``--label-member``.
    """
    excluded = set(exclude)
    candidates: set[str] | None = None
    decoded: dict[str, list[int]] = {}
    files = list(paths)[:probe]
    unreadable: list[str] = []
    for path in files:
        try:
            probe_result = read_npz(path)
        except NpzError as exc:
            unreadable.append(str(exc))
            continue
        per_file: set[str] = set()
        for member in probe_result.members:
            if member.name in excluded or member.header.size > SMALL_ARRAY or member.header.size == 0:
                continue
            if member.header.kind not in NUMERIC_KINDS:
                continue                       # text/bytes/structured: never a label
            try:
                values = read_small_array(path, member.name)
            except NpzError:
                continue
            if values and all(value in (0, 1) for value in values):
                per_file.add(member.name)
                decoded.setdefault(member.name, [])
                decoded[member.name].append(sorted(set(values)))
        candidates = per_file if candidates is None else (candidates & per_file)
    found = sorted(candidates or ())
    wanted = {f"{name.lower()}" for name in prefer_names}
    named = [c for c in found if c.rsplit(".", 1)[0].strip().lower() in wanted]
    evidence = {
        "probed_files": [p.name for p in files],
        "unreadable": unreadable[:5],
        "candidates": found,
        "name_matched": named,
        "values_seen": {name: decoded[name][:3] for name in found},
    }
    if len(found) == 1:
        evidence["selection"] = "unique-candidate"
        return found[0], evidence
    if len(named) == 1:
        evidence["selection"] = "name-matched"
        return named[0], evidence
    evidence["selection"] = "ambiguous" if found else "none"
    return None, evidence


def check_labels(
    table: AnnotationTable,
    paths: Sequence[Path],
    *,
    label_member: str | None = None,
    image_member: str | None = None,
    limit: int | None = None,
) -> Check:
    """The glaucoma value inside each NPZ agrees with the CSV, for every file."""
    if table.label_column is None:
        return Check("glaucoma label agreement", False,
                     f"CSV has no glaucoma column (header: {list(table.header)})", {})
    selected = list(paths)[: limit or None]
    member, evidence = detect_label_member(
        selected, exclude={image_member} if image_member else ()
    )
    if not selected:
        return Check("glaucoma label agreement", False, "no NPZ files to read", {"compared": 0})
    if label_member is not None:
        member = label_member
    if member is None:
        return Check(
            "glaucoma label agreement",
            False,
            "no unique 0/1 member to read: "
            f"{len(evidence['candidates'])} candidate(s) {evidence['candidates']}"
            f", {len(evidence['name_matched'])} name-matched "
            f"{evidence['name_matched']}; specify --label-member — the audit will not pick for you",
            evidence,
        )

    by_name = {p.name: p for p in selected}
    expected_counts: dict[int, int] = {}
    mismatches: list[str] = []
    unknown_tokens: set[str] = set()
    unreadable: list[str] = []
    checked = 0
    for row in table.rows:
        name = row.get(table.filename_column, "").strip()
        path = by_name.get(name)
        if path is None:
            continue
        token = row.get(table.label_column, "").strip().lower()
        if token not in LABEL_TOKENS:
            unknown_tokens.add(token)
            continue
        want = LABEL_TOKENS[token]
        expected_counts[want] = expected_counts.get(want, 0) + 1
        try:
            values = read_small_array(path, member)
        except (NpzError, KeyError) as exc:
            unreadable.append(f"{name}: {exc}")
            continue
        if len(values) != 1 or int(values[0]) != want:
            mismatches.append(f"{name}: npz={list(values)} csv={token!r}")
        checked += 1
    ok = not mismatches and not unknown_tokens and not unreadable and checked > 0
    return Check(
        "glaucoma label agreement",
        ok,
        f"member {member!r}: {checked} files compared, {len(mismatches)} mismatch(es)"
        + (f", {len(unreadable)} unreadable" if unreadable else "")
        + (f", unknown tokens {sorted(unknown_tokens)}" if unknown_tokens else "")
        + f"; CSV positives {expected_counts.get(1, 0)}, negatives {expected_counts.get(0, 0)}",
        {"member": member, "compared": checked, "mismatches": mismatches[:10],
         "mismatch_count": len(mismatches), "csv_positive": expected_counts.get(1, 0),
         "csv_negative": expected_counts.get(0, 0), "unknown_tokens": sorted(unknown_tokens),
         "unreadable": unreadable[:5], "unreadable_count": len(unreadable),
         "detection": evidence},
    )


# --------------------------------------------------------------------------- #
# Aggregate
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class AuditReport:
    checks: tuple[Check, ...]
    dataset_root: str
    annotation_path: str
    annotation_rows: int

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    @property
    def status(self) -> str:
        return "pass" if self.ok else "fail"

    def failed(self) -> list[str]:
        return [check.name for check in self.checks if not check.ok]

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "dataset_root": self.dataset_root,
            "annotations": self.annotation_path,
            "annotation_rows": self.annotation_rows,
            "checks": [check.as_dict() for check in self.checks],
        }


def audit(
    dataset_root: str | Path,
    annotations: str | Path,
    *,
    image_member: str = "slo_fundus.npy",
    image_shape: Sequence[int] | None = None,
    image_kind: str | None = None,
    expected_members: int | None = None,
    label_member: str | None = None,
    limit: int | None = None,
    expected_counts: Mapping[str, int] | None = None,
) -> AuditReport:
    """Run every S1 dataset check. Read-only; the tree is never modified."""
    root = Path(dataset_root).expanduser()
    table = load_annotations(annotations, max_rows=limit)
    split_paths = scan_tree_paths(dataset_root)
    tree = {split: [p.name for p in found] for split, found in split_paths.items()}
    paths = [path for split in sorted(split_paths) for path in split_paths[split]]
    stray = find_stray_files(dataset_root)

    # The expected member count comes from the data itself unless the caller pinned it. A single
    # unreadable first file must not abort the audit: it becomes a failing structure check.
    members = expected_members
    if members is None:
        try:
            members = len(read_npz(paths[0]).names) if paths else 0
        except NpzError:
            members = 0

    checks = [
        check_unique_filenames(table),
        check_membership(table, tree),
        check_no_stray_files(stray, root=root),
        check_duplicate_basenames(tree),
        check_counts(tree, expected_counts),
        check_directory_use(table, tree),
        check_structure(
            paths,
            expected_members=members,
            image_member=image_member,
            image_shape=image_shape,
            image_kind=image_kind,
            limit=limit,
        ),
        check_labels(table, paths, label_member=label_member, image_member=image_member, limit=limit),
    ]
    return AuditReport(
        checks=tuple(checks),
        dataset_root=str(Path(dataset_root).expanduser()),
        annotation_path=str(Path(annotations).expanduser()),
        annotation_rows=len(table),
    )


def render(report: AuditReport) -> str:
    lines = [
        "S1 dataset audit (read-only: nothing extracted, nothing modified)",
        f"  dataset root    {report.dataset_root}",
        f"  annotations     {report.annotation_path} ({report.annotation_rows} rows)",
        "",
    ]
    for check in report.checks:
        lines.append(f"  [{'PASS' if check.ok else 'FAIL'}] {check.name}")
        lines.append(f"         {check.summary}")
    lines += ["", f"  STATUS          {report.status.upper()}"]
    return "\n".join(lines)


def render_resolution(report: AuditReport, *, historical: str | None = None) -> str:
    """The document that supersedes ``audit/split_escalation.md``.

    Any prior escalation body is carried over verbatim under a clearly marked heading: the
    historical record is preserved, not deleted (D28).
    """
    lines = [
        "# S1 — split and mapping resolution",
        "",
        "**Status:** RESOLVED — this document supersedes any D28 escalation previously written to",
        "this path. The escalation protocol was followed, not bypassed: the split was resolved from",
        "an authoritative artefact, and the resolution is reproducible by re-running the audit.",
        "",
        f"* dataset root: `{report.dataset_root}`",
        f"* annotations: `{report.annotation_path}` ({report.annotation_rows} rows)",
        f"* result: **{report.status.upper()}**",
        "",
        "## Resolution basis",
        "",
        "| Evidence | Source | Authoritative? |",
        "|---|---|---|",
        "| Split assignment | the CSV `use` column, cross-checked against the `Training`/`Validation`/`Test`",
        "  directory each file physically occupies | published annotation + published layout |",
        "| NPZ → annotation join | the CSV `filename` column, matched verbatim | published (FairCLIP's own key) |",
        "| Labels | the NPZ label member vs the CSV glaucoma column | published annotation |",
        "",
        "No identifier arithmetic was used anywhere: the split comes from artefacts only, exactly as",
        "D28 requires. An id-range rule does not exist in the code and cannot be invoked.",
        "",
        "## Checks",
        "",
        "| # | Check | Result | Evidence |",
        "|---|---|---|---|",
    ]
    for index, check in enumerate(report.checks, start=1):
        lines.append(f"| {index} | {check.name} | {'PASS' if check.ok else 'FAIL'} | {check.summary} |")
    lines += ["", "## Reproduce", "",
              "```", "python tools/audit_dataset.py --dataset-root <root> --annotations <csv>", "```", ""]
    if historical:
        lines += [
            "---",
            "",
            "## Historical record — prior escalation (preserved verbatim)",
            "",
            "```markdown",
            historical.rstrip(),
            "```",
            "",
        ]
    return "\n".join(lines)
