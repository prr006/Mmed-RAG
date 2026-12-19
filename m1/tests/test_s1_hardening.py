"""S1 hardening gate — adversarial formats, blind spots and PHI hygiene (G-DATA, part 3).

Every case here is something the first real-dataset run taught us to distrust, or something a
malformed archive could do to the audit. All fixtures are synthesised from ``struct``/``zipfile``;
no real image, note or patient record exists in this file.
"""

from __future__ import annotations

import contextlib
import io
import json
import struct
import tempfile
import zipfile
from pathlib import Path

from m1.data import audit as A
from m1.data import npz as N

GATE = "G-DATA"

PHI = "PERSON"


# --------------------------------------------------------------------------- #
# Writers: .npy in every on-disk version, and NPZ containers
# --------------------------------------------------------------------------- #
def _npy(descr, shape=(), payload: bytes = b"", *, version: int = 1, fortran: bool = False) -> bytes:
    spec = repr({"descr": descr, "fortran_order": fortran, "shape": tuple(shape)})
    prefix = 10 if version == 1 else 12
    encoded = spec.encode("utf-8" if version >= 3 else "latin1")
    pad = (64 - (prefix + len(encoded) + 1) % 64) % 64      # payload starts on a 64-byte boundary
    header = encoded + b" " * pad + b"\n"
    length = struct.pack("<H", len(header)) if version == 1 else struct.pack("<I", len(header))
    return b"\x93NUMPY" + bytes([version, 0]) + length + header + payload


def _npz(path: Path, members: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def _label(value: int, *, descr: str = "|u1") -> bytes:
    code = {"|u1": "<B", "<u2": "<H", "<f4": "<f", "<f8": "<d", "<i4": "<i"}[descr]
    return _npy(descr, (1,), struct.pack(code, value))


def _standard_members(label: int = 1, *, image=(16, 16), age_descr: str = "|u1",
                      label_descr: str = "|u1", image_kind: str = "|u1") -> dict[str, bytes]:
    return {
        "slo_fundus.npy": _npy(image_kind, image, bytes(image[0] * image[1])),
        "age.npy": _npy(age_descr, (1,), struct.pack("<H" if age_descr == "<u2" else "<B", 60)),
        "glaucoma.npy": _label(label, descr=label_descr),
        "race.npy": _npy("|u1", (1,), b"\x02"),
        "gender.npy": _npy("|u1", (1,), b"\x01"),
        "ethnicity.npy": _npy("|u1", (1,), b"\x00"),
        "dataset.npy": _npy("|u1", (1,), b"\x01"),
        "height.npy": _npy("<i8", (1,), struct.pack("<q", 664)),
    }


# --------------------------------------------------------------------------- #
# .npy format coverage
# --------------------------------------------------------------------------- #
def test_format_version_2_header_parses() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _npz(Path(tmp) / "a.npz", {"glaucoma.npy": _npy("|u1", (1,), b"\x01", version=2)})
        probe = N.read_npz(path)
        assert probe.member("glaucoma.npy").header.version == (2, 0)
        assert N.read_small_array(path, "glaucoma.npy") == (1,)


def test_format_version_3_header_is_utf8() -> None:
    structured = [("aé", "<i4")]                       # non-ASCII field name requires v3/UTF-8
    with tempfile.TemporaryDirectory() as tmp:
        path = _npz(Path(tmp) / "a.npz", {"x.npy": _npy(structured, (1,), b"\x01\x00\x00\x00", version=3)})
        header = N.read_npz(path).member("x.npy").header
    assert header.version == (3, 0)
    assert header.structured and header.kind == "structured"


def test_an_absurd_declared_header_length_is_refused_before_allocating() -> None:
    raw = b"\x93NUMPY\x02\x00" + struct.pack("<I", 200_000_000) + b"{"
    try:
        N.parse_npy_header(raw)
    except N.NpzError as exc:
        assert str(N.MAX_HEADER_BYTES) in str(exc)
        return
    raise AssertionError("a 200 MB header length was accepted")


def test_truncated_and_corrupt_headers_are_named() -> None:
    for raw, fragment in (
        (b"not an npy at all", "bad magic"),
        (b"\x93NUMPY\x01\x00" + struct.pack("<H", 500) + b"{", "truncated"),
        (b"\x93NUMPY\x09\x00" + struct.pack("<I", 10), "unsupported .npy format version"),
    ):
        try:
            N.parse_npy_header(raw)
        except N.NpzError as exc:
            assert fragment in str(exc), (fragment, str(exc))
        else:
            raise AssertionError(f"accepted malformed header {raw[:12]!r}")


def test_structured_dtype_is_reported_but_never_decoded() -> None:
    structured = [("a", "<i4"), ("b", "<f8")]
    with tempfile.TemporaryDirectory() as tmp:
        path = _npz(Path(tmp) / "a.npz", {"rec.npy": _npy(structured, (2,), bytes(24))})
        header = N.read_npz(path).member("rec.npy").header
        assert header.structured and header.kind == "structured"
        try:
            N.read_small_array(path, "rec.npy")
        except N.NpzError as exc:
            assert "not a numeric type" in str(exc)
            return
    raise AssertionError("a structured dtype was decoded as if it were a number")


def test_float16_float64_and_scalars_decode() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _npz(Path(tmp) / "a.npz", {
            "half.npy": _npy("<f2", (1,), struct.pack("<e", 1.0)),
            "double.npy": _npy("<f8", (1,), struct.pack("<d", 1.0)),
            "scalar.npy": _npy("<i4", (), struct.pack("<i", 7)),
        })
        assert N.read_small_array(path, "half.npy") == (1.0,)
        assert N.read_small_array(path, "double.npy") == (1.0,)
        assert N.read_small_array(path, "scalar.npy") == (7,)
        assert N.read_npz(path).member("scalar.npy").header.size == 1


def test_unicode_member_is_structural_only() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _npz(Path(tmp) / "a.npz", {"text.npy": _npy("<U5", (1,), "hello".encode("utf-32-le"))})
        header = N.read_npz(path).member("text.npy").header
        assert header.kind == "U5"
        try:
            N.read_small_array(path, "text.npy")
        except N.NpzError as exc:
            assert "not a numeric type" in str(exc)
            return
    raise AssertionError("a unicode member was decoded as a number")


def test_fortran_order_is_parsed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _npz(Path(tmp) / "a.npz", {"x.npy": _npy("<f4", (2,), bytes(8), fortran=True)})
        assert N.read_npz(path).member("x.npy").header.fortran_order is True


# --------------------------------------------------------------------------- #
# Malformed archives
# --------------------------------------------------------------------------- #
def test_duplicate_members_are_detected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dup.npz"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("glaucoma.npy", _label(1))
            zf.writestr("glaucoma.npy", _label(0))      # allowed by ZIP, ambiguous to read
        probe = N.read_npz(path)
    assert probe.duplicates == ("glaucoma.npy",)


def test_too_many_members_is_refused_not_truncated() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        members = {f"m{i}.npy": _label(i % 2) for i in range(N.MAX_MEMBERS + 1)}
        path = _npz(Path(tmp) / "big.npz", members)
        try:
            N.read_npz(path)
        except N.NpzError as exc:
            assert "more than" in str(exc)
            return
    raise AssertionError("a 1025-member archive was silently truncated")


def test_non_zip_and_empty_files_are_named() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "fake.npz"
        fake.write_bytes(b"this is not a zip")
        empty = Path(tmp) / "empty.npz"
        empty.write_bytes(b"")
        for path in (fake, empty):
            for call in (lambda p=path: N.read_npz(p), lambda p=path: N.read_small_array(p, "x.npy")):
                try:
                    call()
                except N.NpzError as exc:
                    assert "not a valid ZIP/NPZ" in str(exc), str(exc)
                else:
                    raise AssertionError(f"{path.name} was accepted")


def test_a_missing_member_is_named() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _npz(Path(tmp) / "a.npz", {"glaucoma.npy": _label(1)})
        try:
            N.read_small_array(path, "nope.npy")
        except N.NpzError as exc:
            assert "no member" in str(exc)
            return
    raise AssertionError("a missing member was silently tolerated")


# --------------------------------------------------------------------------- #
# Tree blind spots
# --------------------------------------------------------------------------- #
def _tree_with_csv(root: Path, rows: list[tuple[str, str, str]], *, extra_files: dict[str, int] | None = None):
    """rows = (name, use, label). Returns (root, csv)."""
    for name, use, label in rows:
        _npz(root / use / name, _standard_members(1 if label == "yes" else 0))
    for relative, label in (extra_files or {}).items():
        _npz(root / relative, _standard_members(label))
    folder = root.parent / "annotations"
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / "data_summary.csv"
    csv_path.write_text(
        "filename,note,use,glaucoma\n"
        + "".join(f'{name},"note, with comma",{use},{label}\n' for name, use, label in rows),
        encoding="utf-8",
    )
    return root, csv_path


BASE_ROWS = [("data_00001.npz", "Training", "no"), ("data_00002.npz", "Validation", "yes"),
             ("data_00003.npz", "Test", "no")]


def _audit(root: Path, csv_path: Path, **kwargs) -> A.AuditReport:
    defaults = dict(expected_counts={"training": 1, "validation": 1, "test": 1})
    defaults.update(kwargs)
    return A.audit(root, csv_path, **defaults)


def test_a_stray_file_outside_the_split_directories_is_caught() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS,
                                        extra_files={"data_99999.npz": 0, "Extra/data_88888.npz": 1})
        report = _audit(root, csv_path)
    check = next(c for c in report.checks if c.name.startswith("no stray"))
    assert not check.ok and check.data["stray_count"] == 2
    assert report.status == "fail"


def test_a_file_nested_inside_a_split_directory_is_counted() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        _npz(root / "Training" / "nested" / "data_00009.npz", _standard_members(0))
        tree = A.scan_tree(root)
    assert "data_00009.npz" in tree["training"]


def test_duplicate_basenames_across_splits_are_caught() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        _npz(root / "Test" / "data_00001.npz", _standard_members(1))     # same name as a Training file
        report = _audit(root, csv_path)
    check = next(c for c in report.checks if c.name.startswith("no duplicate filenames"))
    assert not check.ok and check.data["duplicate_count"] == 1


def test_a_case_only_filename_difference_is_reported_as_such() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        (root / "Test" / "data_00003.npz").rename(root / "Test" / "DATA_00003.npz")
        report = _audit(root, csv_path)
    check = next(c for c in report.checks if c.name == "file set matches CSV")
    assert not check.ok and check.data["case_only_count"] == 2, check.data
    assert "differ only by case" in check.summary


# --------------------------------------------------------------------------- #
# Robustness: a bad file must be reported, never crash the audit
# --------------------------------------------------------------------------- #
def test_a_corrupt_npz_fails_the_structure_check_without_crashing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        (root / "Test" / "data_00003.npz").write_bytes(b"truncated garbage")
        report = _audit(root, csv_path)
    structure = next(c for c in report.checks if c.name == "NPZ structure")
    assert not structure.ok and structure.data["unreadable"], structure.summary
    assert report.status == "fail"


def test_an_unreadable_first_file_does_not_abort_the_audit() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        for path in root.rglob("*.npz"):
            path.write_bytes(b"nope")
        report = _audit(root, csv_path)
    assert [c.name for c in report.checks][0] == "filenames unique"       # all checks ran
    assert report.status == "fail"


def test_cli_reports_a_corrupt_archive_without_a_traceback() -> None:
    import tools.audit_dataset as CLI

    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        for path in root.rglob("*.npz"):
            path.write_bytes(b"nope")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = CLI.main(["--dataset-root", str(root), "--annotations", str(csv_path),
                             "--image-shape", "16x16", "--members", "8",
                             "--expect-counts", "training=1,validation=1,test=1"])
    assert code == 2
    assert "Traceback" not in out.getvalue() + err.getvalue()
    assert "STATUS          FAIL" in out.getvalue()


def test_reports_are_deterministic_and_serialisable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        first = json.dumps(_audit(root, csv_path).as_dict(), sort_keys=True)
        second = json.dumps(_audit(root, csv_path).as_dict(), sort_keys=True)
    assert first == second
    assert json.loads(first)["status"] in {"pass", "fail"}


# --------------------------------------------------------------------------- #
# PHI hygiene — clinical note text never reaches a message or a report
# --------------------------------------------------------------------------- #
def test_note_text_never_appears_in_errors_or_reports() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        text = csv_path.read_text(encoding="utf-8").replace(
            'data_00002.npz,"note, with comma",Validation,yes',
            f'data_00002.npz,"{PHI} has glaucoma, 5\' tall",Validation,maybe',
        )
        csv_path.write_text(text, encoding="utf-8")
        report = _audit(root, csv_path)
    blob = json.dumps(report.as_dict())
    assert PHI not in blob
    assert "glaucoma, 5" not in blob
    assert any(not c.ok for c in report.checks)


def test_ragged_row_error_never_echoes_the_note() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data_summary.csv"
        path.write_text(
            "filename,note,use,glaucoma\n"
            f"data_00001.npz,{PHI} is 5 feet, 2 inches tall,Training,no\n",  # unquoted comma -> 5 cells
            encoding="utf-8",
        )
        try:
            A.load_annotations(path)
        except A.AuditError as exc:
            assert "ragged row" in str(exc) and PHI not in str(exc)
            return
    raise AssertionError("an unquoted comma was accepted")


# --------------------------------------------------------------------------- #
# Split semantics stay strict
# --------------------------------------------------------------------------- #
def test_signed_width_variation_is_still_rejected() -> None:
    """U1/U2 is the real variation. I2 for one file is not, and must not be tolerated."""
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        _npz(root / "Training" / "data_00001.npz", _standard_members(0, age_descr="<u2"))
        _npz(root / "Validation" / "data_00002.npz",
             {**_standard_members(1), "age.npy": _npy("<i2", (1,), struct.pack("<h", 60))})
        report = _audit(root, csv_path)
    check = next(c for c in report.checks if c.name == "NPZ structure")
    assert not check.ok and "dtype varies illegally" in check.summary


def test_a_float_encoded_label_is_accepted_as_a_candidate() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        for name, use, label in BASE_ROWS:
            _npz(root / use / name, _standard_members(1 if label == "yes" else 0, label_descr="<f8"))
        report = _audit(root, csv_path)
    check = next(c for c in report.checks if c.name == "glaucoma label agreement")
    assert check.ok, check.summary
    assert check.data["member"] == "glaucoma.npy"


def test_an_empty_tree_never_reports_a_vacuous_pass() -> None:
    """A wrong root or a failed extraction must not look like "0 problems"."""
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        empty = Path(tmp) / "empty"
        empty.mkdir()
        report = _audit(empty, csv_path, expected_counts=None)
    by_name = {c.name: c for c in report.checks}
    assert not by_name["directory vs CSV use"].ok
    assert not by_name["glaucoma label agreement"].ok
    assert by_name["glaucoma label agreement"].summary == "no NPZ files to read"
    assert report.status == "fail"


def test_files_left_at_the_root_are_caught_as_stray() -> None:
    """The classic bad extraction: every file present, none inside a split directory."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "extracted"
        root.mkdir()
        for name, _use, label in BASE_ROWS:
            _npz(root / name, _standard_members(1 if label == "yes" else 0))
        csv_path = Path(tmp) / "data_summary.csv"
        csv_path.write_text(
            "filename,note,use,glaucoma\n"
            + "".join(f'{n},"x, y",{u},{l}\n' for n, u, l in BASE_ROWS), encoding="utf-8")
        report = _audit(root, csv_path, expected_counts=None)
    stray = next(c for c in report.checks if c.name.startswith("no stray"))
    assert not stray.ok and stray.data["stray_count"] == 3
    assert report.status == "fail"


# --------------------------------------------------------------------------- #
# Unicode width variation — the release's real age representation
#
# Operator evidence, 2026-12-19: 9,998 `age.npy` members are `<U2` and two are `<U1>`
# (Training/data_04624.npz, Test/data_09450.npz). Age is Unicode decimal text. The policy is
# member-scoped and width-scoped: nothing else may vary, and an unobserved width fails.
# --------------------------------------------------------------------------- #
def _unicode_age(text: str) -> bytes:
    width = len(text)
    return _npy(f"<U{width}", (1,), text.encode("utf-32-le"))


def test_unicode_width_variation_is_accepted_for_age_only() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        # three files: two wide (U2), one narrow (U1) — the release's exact shape
        _npz(root / "Training" / "data_00001.npz",
             {**_standard_members(0), "age.npy": _unicode_age("60")})
        _npz(root / "Validation" / "data_00002.npz",
             {**_standard_members(1), "age.npy": _unicode_age("61")})
        _npz(root / "Test" / "data_00003.npz",
             {**_standard_members(0), "age.npy": _unicode_age("9")})
        report = _audit(root, csv_path)
    check = next(c for c in report.checks if c.name == "NPZ structure")
    assert check.ok, check.summary
    assert check.data["width_only_variation"] == {"age.npy": ["U1", "U2"]}
    assert report.status == "pass"


def test_unicode_width_variation_in_another_member_is_refused() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        _npz(root / "Training" / "data_00001.npz",
             {**_standard_members(0), "race.npy": _npy("<U2", (1,), "ab".encode("utf-32-le"))})
        _npz(root / "Test" / "data_00003.npz",
             {**_standard_members(0), "race.npy": _npy("<U1", (1,), "a".encode("utf-32-le"))})
        report = _audit(root, csv_path)
    check = next(c for c in report.checks if c.name == "NPZ structure")
    assert not check.ok
    assert "dtype varies illegally for race.npy" in check.summary


def test_an_unobserved_unicode_width_for_age_is_refused() -> None:
    """U1/U2 are verified. U4 is not, and must not be absorbed by a family-wide rule."""
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        _npz(root / "Training" / "data_00001.npz",
             {**_standard_members(0), "age.npy": _unicode_age("60")})
        _npz(root / "Test" / "data_00003.npz",
             {**_standard_members(0), "age.npy": _npy("<U4", (1,), "0060".encode("utf-32-le"))})
        report = _audit(root, csv_path)
    check = next(c for c in report.checks if c.name == "NPZ structure")
    assert not check.ok and "age.npy" in check.summary


def test_mixing_unicode_and_integer_age_is_not_width_variation() -> None:
    """U1 vs u1 is a representation change, not a width change."""
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        _npz(root / "Training" / "data_00001.npz",
             {**_standard_members(0), "age.npy": _unicode_age("9")})
        _npz(root / "Test" / "data_00003.npz",
             {**_standard_members(0), "age.npy": _npy("|u1", (1,), b"\x09")})
        report = _audit(root, csv_path)
    check = next(c for c in report.checks if c.name == "NPZ structure")
    assert not check.ok
    assert "families" in check.summary


def test_unsigned_width_variation_still_works_anywhere() -> None:
    """The pre-existing rule is unchanged: unsigned widths may vary for any member."""
    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        _npz(root / "Training" / "data_00001.npz",
             {**_standard_members(0), "race.npy": _npy("<u2", (1,), b"\x01\x00")})
        _npz(root / "Test" / "data_00003.npz",
             {**_standard_members(0), "race.npy": _npy("|u1", (1,), b"\x01")})
        report = _audit(root, csv_path)
    check = next(c for c in report.checks if c.name == "NPZ structure")
    assert check.ok, check.summary
    assert check.data["width_only_variation"] == {"race.npy": ["u1", "u2"]}


def test_the_width_policy_decision_table() -> None:
    """The rule itself, at the policy layer — no filesystem involved."""
    from m1.data.audit import width_only_variation as allowed

    assert allowed("age.npy", {"U1", "U2"}) is True
    assert allowed("age.npy", {"U1", "U4"}) is False          # width never observed
    assert allowed("age.npy", {"U1", "u1"}) is False          # family change
    assert allowed("age.npy", {"U2", "U2"}) is False          # duplicates, nothing varies
    assert allowed("race.npy", {"U1", "U2"}) is False         # not an age member
    assert allowed("glaucoma.npy", {"u1", "u2"}) is True      # unsigned rule, any member
    assert allowed("glaucoma.npy", {"u1", "i1"}) is False     # signed vs unsigned
    assert allowed("glaucoma.npy", {"u2", "i2"}) is False     # equal width, different family
    assert allowed("age.npy", {"structured"}) is False        # no comparable width


def test_cli_end_to_end_with_the_release_age_representation() -> None:
    """The operator's exact next run, in miniature: 8 members, Unicode age U2 + U1, exit 0.

    This is the end-to-end shape of the Windows audit that found the defect, so a regression
    reopens here rather than on the operator's machine.
    """
    import tools.audit_dataset as CLI

    with tempfile.TemporaryDirectory() as tmp:
        root, csv_path = _tree_with_csv(Path(tmp) / "extracted", BASE_ROWS)
        _npz(root / "Training" / "data_00001.npz",
             {**_standard_members(0), "age.npy": _unicode_age("56")})
        _npz(root / "Validation" / "data_00002.npz",
             {**_standard_members(1), "age.npy": _unicode_age("57")})
        _npz(root / "Test" / "data_00003.npz",
             {**_standard_members(0), "age.npy": _unicode_age("9")})
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = CLI.main(["--dataset-root", str(root), "--annotations", str(csv_path),
                             "--image-shape", "16x16", "--members", "8",
                             "--expect-counts", "training=1,validation=1,test=1"])
    text = out.getvalue()
    assert code == 0, text + err.getvalue()
    assert text.count("[PASS]") == 8
    assert "width-only variation: age.npy{U1,U2}" in text
    assert "STATUS          PASS" in text
