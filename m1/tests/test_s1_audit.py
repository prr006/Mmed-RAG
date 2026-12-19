"""S1 audit gate — external CSV, NPZ structure, label reconciliation (G-DATA, part 2).

Synthetic data only: every NPZ here is written by hand from ``struct`` and ``zipfile``, with no
NumPy and no real patient data. What is being proved is that the audit **fails** on each way a
dataset can be wrong, and passes only when all six claims hold at once.
"""

from __future__ import annotations

import contextlib
import io
import json
import inspect
import struct
import tempfile
import zipfile
from pathlib import Path

from m1.data import audit as A
from m1.data import npz as N

GATE = "G-DATA"

#: The real image geometry. Small here (8x8) so the fixture stays instant; the audit does not
#: care about the pixel count, only that the geometry is constant and matches expectation.
SHAPE = (16, 16)          # 256 elements: above the 64-element audit limit, so never decoded


# --------------------------------------------------------------------------- #
# Fixture helpers — hand-written .npy, exactly as numpy would lay it out
# --------------------------------------------------------------------------- #
def _npy(descr: str, shape: tuple[int, ...], payload: bytes) -> bytes:
    spec = repr({"descr": descr, "fortran_order": False, "shape": shape})
    pad = (64 - (10 + len(spec) + 1) % 64) % 64          # payload starts on a 64-byte boundary
    header = spec + " " * pad + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin1") + payload


def _npz(path: Path, *, label: int = 1, age_wide: bool = False, members: int = 8,
         image_shape: tuple[int, int] = SHAPE, image: str = "slo_fundus",
         label_member: str = "glaucoma", extra_bool: bool = False,
         image_kind: str = "|u1", age_kind: str | None = None, drop: str | None = None) -> Path:
    parts = {
        f"{image}.npy": _npy(image_kind, image_shape, bytes(image_shape[0] * image_shape[1])),
        "age.npy": _npy(age_kind or ("<u2" if age_wide else "|u1"), (1,),
                        struct.pack("<H" if age_wide else "<B", 60)),
        f"{label_member}.npy": _npy("|u1", (1,), bytes([label])),
        "race.npy": _npy("|u1", (1,), bytes([2])),
        "gender.npy": _npy("|u1", (1,), bytes([1])),
        "ethnicity.npy": _npy("|u1", (1,), bytes([0])),
        "dataset.npy": _npy("|u1", (1,), bytes([1])),
        "height.npy": _npy("<i8", (1,), struct.pack("<q", 664)),
    }
    if extra_bool:
        parts["flag.npy"] = _npy("|u1", (1,), bytes([0]))
    if drop:
        parts.pop(f"{drop}.npy", None)
    assert len(parts) == members, (len(parts), members)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for name, data in parts.items():
            zf.writestr(name, data)
    return path


def _tree(root: Path, *, shape: dict[str, int] | None = None, labels: dict[str, str] | None = None,
          csv_split: bool = True, drop_row: str | None = None, extra_file: str | None = None,
          ghost_row: str | None = None, csv_name: str = "data_summary.csv",
          **npz_kwargs) -> tuple[Path, Path]:
    """Build a tree plus an *external* annotation CSV (outside the tree, as on Windows)."""
    shape = shape or {"Training": 4, "Validation": 2, "Test": 3}
    rows, index = [], 0
    for directory, count in shape.items():
        for _ in range(count):
            index += 1
            name = f"data_{index:05d}.npz"
            label_value = 1 if index % 2 else 0
            _npz(root / directory / name, label=label_value, **npz_kwargs)
            split = labels.get(name, directory) if labels else directory
            rows.append((name, split, "yes" if label_value else "no"))
    if extra_file:
        _npz(root / "Training" / f"{extra_file}.npz", label=1, **npz_kwargs)
    if drop_row:
        rows = [row for row in rows if row[0] != drop_row]
    if ghost_row:
        rows.append((ghost_row, "Training", "no"))
    annotations = root.parent / "annotations" / csv_name
    annotations.parent.mkdir(parents=True, exist_ok=True)
    header = "filename,use,glaucoma\n" if csv_split else "filename,glaucoma\n"
    body = "".join(
        f"{name},{split},{label}\n" if csv_split else f"{name},{label}\n"
        for name, split, label in rows
    )
    annotations.write_text(header + body, encoding="utf-8")
    return root, annotations


def _audit(root: Path, annotations: Path, **kwargs) -> A.AuditReport:
    defaults = dict(expected_counts={"training": 4, "validation": 2, "test": 3})
    defaults.update(kwargs)
    return A.audit(root, annotations, **defaults)


# --------------------------------------------------------------------------- #
# NPY / NPZ reading
# --------------------------------------------------------------------------- #
def test_npy_headers_and_small_values_are_decoded() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _npz(Path(tmp) / "a.npz", label=0, age_wide=True)
        assert N.read_small_array(path, "glaucoma.npy") == (0,)
        assert N.read_small_array(path, "age.npy") == (60,)
        assert N.read_small_array(path, "height.npy") == (664,)


def test_the_image_payload_is_never_decoded() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _npz(Path(tmp) / "a.npz")
        try:
            N.read_small_array(path, "slo_fundus.npy")
        except N.NpzError as exc:
            assert "refusing to decode" in str(exc)
            return
        raise AssertionError("a 64-element audit decoded a pixel payload")


def test_member_schema_is_reported_without_interpreting_names() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        probe = N.read_npz(_npz(Path(tmp) / "a.npz"))
        assert len(probe.names) == 8
        assert probe.member("slo_fundus.npy").label == "16/16:u1"
        assert probe.member("age.npy").header.kind == "u1"


# --------------------------------------------------------------------------- #
# CSV-side checks
# --------------------------------------------------------------------------- #
def test_duplicate_annotation_rows_are_caught() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        annotations.write_text(annotations.read_text() + "data_00001.npz,Training,no\n", encoding="utf-8")
        check = A.check_unique_filenames(A.load_annotations(annotations))
    assert not check.ok and check.data["duplicates"] == ["data_00001.npz"]


def test_missing_and_extra_files_are_both_caught() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted", ghost_row="data_99999.npz", extra_file="stray")
        report = _audit(root, annotations)
    membership = next(c for c in report.checks if c.name == "file set matches CSV")
    assert not membership.ok
    assert membership.data["missing_count"] == 1 and membership.data["extra_count"] == 1
    assert report.status == "fail"


def test_counts_default_to_the_published_split_sizes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        default_check = A.check_counts(A.scan_tree(root))
        override_check = A.check_counts(A.scan_tree(root), {"training": 4, "validation": 2, "test": 3})
    assert not default_check.ok and "expected" in default_check.summary
    assert override_check.ok


# --------------------------------------------------------------------------- #
# Split and directory mapping
# --------------------------------------------------------------------------- #
def test_a_displaced_file_breaks_the_directory_to_csv_mapping() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted",
                                  labels={"data_00002.npz": "Test"})   # sits in Training
        report = _audit(root, annotations)
    check = next(c for c in report.checks if c.name == "directory vs CSV use")
    assert not check.ok and check.data["mismatch_count"] == 1
    assert "directory=training" in check.data["mismatches"][0]


def test_an_unknown_use_value_is_caught_not_coerced() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted", labels={"data_00003.npz": "holdout"})
        report = _audit(root, annotations)
    check = next(c for c in report.checks if c.name == "directory vs CSV use")
    assert not check.ok and check.data["unknown_values"] == ["holdout"]


def test_absent_split_column_preserves_d28() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted", csv_split=False)
        report = _audit(root, annotations)
    check = next(c for c in report.checks if c.name == "directory vs CSV use")
    assert not check.ok and "D28" in check.summary


# --------------------------------------------------------------------------- #
# NPZ structure
# --------------------------------------------------------------------------- #
def test_width_only_dtype_variation_is_accepted_and_reported() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        _npz(root / "Training" / "data_00001.npz", label=1, age_wide=True)   # the real U1/U2 case
        report = _audit(root, annotations)
    check = next(c for c in report.checks if c.name == "NPZ structure")
    assert check.ok, check.summary
    assert check.data["width_only_variation"] == {"age.npy": ["u1", "u2"]}


def test_illegal_dtype_variation_is_rejected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        _npz(root / "Training" / "data_00001.npz", label=1, age_kind="<f4")   # float, not a width
        report = _audit(root, annotations)
    check = next(c for c in report.checks if c.name == "NPZ structure")
    assert not check.ok and "dtype varies illegally" in check.summary


def test_member_count_drift_is_rejected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        _npz(root / "Validation" / "data_00005.npz", label=0, members=7, drop="age")
        report = _audit(root, annotations)
    check = next(c for c in report.checks if c.name == "NPZ structure")
    assert not check.ok and "member counts" in check.summary


def test_image_geometry_drift_is_rejected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        _npz(root / "Test" / "data_00009.npz", label=1, image_shape=(8, 9))
        report = _audit(root, annotations, image_shape=(8, 8), image_kind="u1")
    check = next(c for c in report.checks if c.name == "NPZ structure")
    assert not check.ok and "image member varies" in check.summary


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def test_label_disagreement_is_caught_per_file() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        _npz(root / "Training" / "data_00001.npz", label=0)        # CSV says yes
        report = _audit(root, annotations)
    check = next(c for c in report.checks if c.name == "glaucoma label agreement")
    assert not check.ok and check.data["mismatch_count"] == 1
    assert "data_00001.npz" in check.data["mismatches"][0]


def test_unknown_label_token_is_not_coerced() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        text = annotations.read_text(encoding="utf-8").replace("data_00001.npz,Training,yes",
                                                               "data_00001.npz,Training,maybe")
        annotations.write_text(text, encoding="utf-8")
        report = _audit(root, annotations)
    check = next(c for c in report.checks if c.name == "glaucoma label agreement")
    assert not check.ok and check.data["unknown_tokens"] == ["maybe"]


def test_ambiguous_label_member_is_refused_not_guessed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted", label_member="a", extra_bool=True, members=9)
        report = _audit(root, annotations)
    check = next(c for c in report.checks if c.name == "glaucoma label agreement")
    assert not check.ok and "specify --label-member" in check.summary
    assert check.data["selection"] == "ambiguous"


def test_explicit_label_member_resolves_the_ambiguity() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted", label_member="a", extra_bool=True, members=9)
        report = _audit(root, annotations, label_member="a.npy")
    check = next(c for c in report.checks if c.name == "glaucoma label agreement")
    assert check.ok, check.summary


def test_label_agreement_passes_on_a_consistent_tree() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        report = _audit(root, annotations)
    check = next(c for c in report.checks if c.name == "glaucoma label agreement")
    assert check.ok and check.data["compared"] == 9
    assert check.data["member"] == "glaucoma.npy"


# --------------------------------------------------------------------------- #
# The workflow that actually runs on Windows
# --------------------------------------------------------------------------- #
def test_external_annotation_csv_outside_the_tree_is_supported() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        assert not str(annotations).startswith(str(root)), "fixture is not external"
        report = _audit(root, annotations)
    assert report.ok, report.failed()
    assert report.annotation_path.endswith("data_summary.csv")


def test_the_audit_cannot_take_an_identifier_range() -> None:
    """Requirement 6: no id arithmetic, enforced by the signatures themselves."""
    for function in (A.audit, A.scan_tree, A.check_counts):
        params = set(inspect.signature(function).parameters)
        assert not any("id" in name.lower().split("_") for name in params), (function.__name__, params)


def test_report_is_serialisable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        payload = json.dumps(_audit(root, annotations).as_dict())
    assert '"status": "pass"' in payload


# --------------------------------------------------------------------------- #
# Resolution document (supersedes the D28 escalation without deleting it)
# --------------------------------------------------------------------------- #
def test_resolution_preserves_the_historical_escalation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        report = _audit(root, annotations)
        historical = "# D28 escalation\n\nHALT: no authoritative split source.\n"
        body = A.render_resolution(report, historical=historical)
    assert body.startswith("# S1 — split and mapping resolution")
    assert "Historical record" in body and "HALT: no authoritative split source." in body
    assert "RESOLVED" in body and "PASS" in body


def test_cli_writes_the_resolution_and_does_not_nest_itself() -> None:
    import tools.audit_dataset as CLI

    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        target = Path(tmp) / "audit" / "split_escalation.md"
        args = ["--dataset-root", str(root), "--annotations", str(annotations),
                "--image-shape", "16x16", "--image-dtype", "u1", "--members", "8",
                "--expect-counts", "training=4,validation=2,test=3",
                "--json", str(Path(tmp) / "audit" / "report.json"),
                "--resolution", str(target)]
        target.parent.mkdir(parents=True, exist_ok=True)
        escalation = "# D28 escalation\n\nHALT: no authoritative split source.\n"
        target.write_text(escalation, encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            assert CLI.main(args) == 0
            first = target.read_text(encoding="utf-8")
            assert CLI.main(args) == 0
            second = target.read_text(encoding="utf-8")
    assert first.startswith("# S1 — split and mapping resolution") and "RESOLVED" in first
    assert first.count("Historical record") == 1
    assert "HALT: no authoritative split source." in first
    # re-running must neither nest the resolution nor lose the escalation it preserved
    assert second.count("Historical record") == 1, "the resolution was nested into itself"
    assert second.count("HALT: no authoritative split source.") == 1


def test_cli_exit_codes_are_zero_two_three() -> None:
    import tools.audit_dataset as CLI

    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        good = ["--dataset-root", str(root), "--annotations", str(annotations),
                "--image-shape", "16x16", "--members", "8",
                "--expect-counts", "training=4,validation=2,test=3"]
        bad = good + ["--expect-counts", "training=4,validation=2,test=4"]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            assert CLI.main(good) == 0
            assert CLI.main(bad) == 2
            assert CLI.main(["--dataset-root", str(Path(tmp) / "nope"),
                             "--annotations", str(annotations)]) == 3


# --------------------------------------------------------------------------- #
# Preflight / fingerprint accept the same external CSV
# --------------------------------------------------------------------------- #
def test_preflight_accepts_an_external_annotation_csv() -> None:
    from tools.preflight_dataset import preflight

    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        report = preflight(roots=[tmp], dataset_root=root, annotations=annotations)
    assert report["status"] == "split-resolved"
    assert report["join_column"]["column"] == "filename"
    assert report["annotations"]["rows"] == 9


def test_fingerprint_verifies_mapping_from_an_external_csv() -> None:
    from tools.fingerprint_archive import fingerprint

    with tempfile.TemporaryDirectory() as tmp:
        root, annotations = _tree(Path(tmp) / "extracted")
        archive = Path(tmp) / "dataset.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            for path in sorted(root.rglob("*.npz")):
                zf.write(path, f"Harvard-FairVLMed/{path.parent.name}/{path.name}")
        report = fingerprint(archive, annotations=annotations)
    assert report["mapping"]["status"] == "verified"
    assert report["mapping"]["overall"]["exact_matches"] == 9
    assert report["annotations"]["values"] == 9


# --------------------------------------------------------------------------- #
# Real-shaped annotation CSV: clinical notes with commas, quotes and newlines
# --------------------------------------------------------------------------- #
REAL_HEADER = ["filename", "age", "gender", "race", "ethnicity", "language",
               "marital_status", "note", "height", "glaucoma", "use"]
NOTE_COMMA = 'ms. PERSON is a 5\' 4" female, black, non-hispanic, english, single. No pain, no floaters.'
NOTE_MULTILINE = "mr. PERSON\nis a 6' tall male, white.\nHe has glaucoma, and a family history."


def _real_csv(path: Path, rows: list[list[str]], *, header: list[str] | None = None,
              bom: bool = True) -> Path:
    """Write a CSV the way the release is written: quoted free-text, BOM, CRLF."""
    import csv as _csv

    buffer = io.StringIO()
    writer = _csv.writer(buffer, quoting=_csv.QUOTE_MINIMAL, lineterminator="\r\n")
    writer.writerow(header or REAL_HEADER)
    writer.writerows(rows)
    payload = buffer.getvalue().encode("utf-8")
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + payload)
    return path


def _row(name: str, *, label: str = "no", use: str = "Training", note: str = NOTE_COMMA) -> list[str]:
    return [name, "56.56", "female", "black", "non-hispanic", "english", "single", note, "664", label, use]


def test_quoted_commas_and_escaped_quotes_round_trip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        table = A.load_annotations(_real_csv(Path(tmp) / "data_summary.csv", [_row("data_00001.npz")]))
    assert table.rows[0]["note"] == NOTE_COMMA
    assert table.rows[0]["filename"] == "data_00001.npz"
    assert table.split_column == "use" and table.label_column == "glaucoma"


def test_a_quoted_newline_is_part_of_the_field_not_a_new_record() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _real_csv(Path(tmp) / "data_summary.csv", [
            _row("data_00001.npz", note=NOTE_MULTILINE),
            _row("data_00002.npz", label="yes", use="Test", note="short note"),
        ])
        table = A.load_annotations(path)
    assert len(table) == 2, f"expected 2 records, parsed {len(table)}"
    assert table.rows[0]["note"] == NOTE_MULTILINE
    assert table.rows[1]["filename"] == "data_00002.npz"
    assert table.rows[1]["glaucoma"] == "yes"


def test_bom_and_crlf_are_handled() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        table = A.load_annotations(_real_csv(Path(tmp) / "s.csv", [_row("data_00001.npz")], bom=True))
    assert table.header[0] == "filename", "the BOM leaked into the first column name"
    assert "\r" not in table.rows[0]["filename"]


def test_a_genuinely_ragged_row_still_fails_and_does_not_echo_the_note() -> None:
    """An unquoted comma in free text yields 12 cells against an 11-column header."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data_summary.csv"
        path.write_text(
            ",".join(REAL_HEADER) + "\n"
            + "data_00001.npz,56.56,female,black,non-hispanic,english,single,"
              "ms. PERSON is 5 feet, no floaters,664,no,Training\n",
            encoding="utf-8",
        )
        try:
            A.load_annotations(path)
        except A.AuditError as exc:
            message = str(exc)
            assert "ragged row" in message and "12 cells" in message
            assert "PERSON" not in message, "the error echoed patient-facing note text"
            return
    raise AssertionError("an unquoted comma was silently accepted")


def test_duplicate_filenames_still_detected_on_real_shaped_rows() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _real_csv(Path(tmp) / "s.csv", [
            _row("data_00001.npz"),
            _row("data_00001.npz", use="Test"),
        ])
        check = A.check_unique_filenames(A.load_annotations(path))
    assert not check.ok and check.data["duplicates"] == ["data_00001.npz"]


def test_header_validation_rejects_blank_and_duplicate_columns() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        blank = _real_csv(Path(tmp) / "a.csv", [_row("data_00001.npz")],
                          header=["filename", "", "glaucoma", "use"])
        try:
            A.load_annotations(blank)
        except A.AuditError as exc:
            assert "blank column name" in str(exc)
        else:
            raise AssertionError("a blank column name was accepted")

        dup = _real_csv(Path(tmp) / "b.csv", [_row("data_00001.npz")],
                        header=["filename", "glaucoma", "glaucoma", "use"])
        try:
            A.load_annotations(dup)
        except A.AuditError as exc:
            assert "repeats column name" in str(exc)
        else:
            raise AssertionError("a duplicated column name was accepted")


def test_full_audit_passes_on_a_real_shaped_csv() -> None:
    """The whole pipeline, with the note column present exactly as the release ships it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "extracted"
        entries = [("Training", "data_00001.npz", "no"), ("Validation", "data_00002.npz", "yes"),
                   ("Test", "data_00003.npz", "no"), ("Test", "data_00004.npz", "yes")]
        rows = []
        for directory, name, label in entries:
            _npz(root / directory / name, label=1 if label == "yes" else 0)
            rows.append(_row(name, label=label, use=directory,
                             note=NOTE_MULTILINE if name == "data_00003.npz" else NOTE_COMMA))
        folder = Path(tmp) / "annotations"
        folder.mkdir(parents=True)
        annotations = _real_csv(folder / "data_summary.csv", rows)
        report = A.audit(root, annotations,
                         expected_counts={"training": 1, "validation": 1, "test": 2})
    assert report.ok, report.failed()


def test_preflight_counts_records_not_physical_lines() -> None:
    from tools.preflight_dataset import read_csv_rows

    with tempfile.TemporaryDirectory() as tmp:
        path = _real_csv(Path(tmp) / "s.csv", [
            _row("data_00001.npz", note=NOTE_MULTILINE),      # spans 3 physical lines
            _row("data_00002.npz"),
        ])
        assert read_csv_rows(path) == 2
        assert path.read_text(encoding="utf-8-sig").count("\n") > 3


def test_fingerprint_column_reader_handles_quoted_commas() -> None:
    from tools.fingerprint_archive import read_csv_column

    with tempfile.TemporaryDirectory() as tmp:
        path = _real_csv(Path(tmp) / "s.csv", [
            _row("data_00001.npz"),
            _row("data_00002.npz", use="Test"),
        ])
        header, values = read_csv_column(path, "filename")
    assert header[0] == "filename"
    assert values == ["data_00001.npz", "data_00002.npz"]
