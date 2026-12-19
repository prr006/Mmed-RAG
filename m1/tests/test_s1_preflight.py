"""S1 preflight gate — split/join resolution and the read-only probes (G-DATA, part 1).

Data-free: synthetic ZIPs and CSVs built in a temp directory. What is being proved is
that the resolver accepts only published artefacts, refuses id arithmetic, and writes
the D28 escalation when it cannot decide.
"""

from __future__ import annotations

import inspect
import json
import zipfile
from pathlib import Path

from m1 import config
from m1.data import source as S

GATE = "G-DATA"


# --------------------------------------------------------------------------- #
# Split detection — authoritative artefacts only
# --------------------------------------------------------------------------- #
def test_directories_are_the_preferred_source() -> None:
    evidence = S.resolve_split(directory_names=["Training", "Validation", "Test", "ReadMe"])
    assert evidence.source == "directories"
    assert "Training" in evidence.detail


def test_directory_matching_is_case_folded() -> None:
    evidence = S.resolve_split(directory_names=["training", "VALIDATION", "test"])
    assert evidence.source == "directories"


def test_partial_directories_do_not_count() -> None:
    try:
        S.resolve_split(directory_names=["Training", "Validation"])
    except S.SplitUnresolved as exc:
        assert "D28" in str(exc) and "audit/split_escalation.md" in str(exc)
        return
    raise AssertionError("two of three split directories were accepted as a split")


def test_split_files_is_accepted_when_directories_are_absent() -> None:
    evidence = S.resolve_split(split_file_rows=10000)
    assert evidence.source == "split_files"


def test_a_split_column_is_accepted_only_by_exact_name() -> None:
    assert S.detect_split_column(["filename", "use", "glaucoma"]) == "use"
    assert S.detect_split_column(["Filename", "Split", "label"]) == "Split"
    for header in (["filename", "id", "glaucoma"], ["image", "file", "label"], []):
        assert S.detect_split_column(header) is None, header


def test_ids_are_never_a_split_source() -> None:
    """Requirement 5, enforced structurally rather than by comment."""
    params = set(inspect.signature(S.resolve_split).parameters)
    assert not any("id" in name.lower() for name in params), params
    try:
        S.SplitEvidence(source="id_range", detail="1-7000")  # type: ignore[arg-type]
    except S.SourceError as exc:
        assert "not an authoritative artefact" in str(exc)
        return
    raise AssertionError("an id-range provenance was constructible")


def test_counts_are_validated_against_canonical_splits() -> None:
    evidence = S.SplitEvidence(
        source="directories", detail="x", counts={config.TRAIN: 7000, config.VAL: 1000, config.TEST: 2000}
    )
    assert "training:7000" in evidence.summary()
    try:
        S.SplitEvidence(source="directories", detail="x", counts={"train": 1})  # type: ignore[dict-item]
    except S.SourceError:
        return
    raise AssertionError("a non-canonical split name was accepted")


# --------------------------------------------------------------------------- #
# Join key — no filename arithmetic
# --------------------------------------------------------------------------- #
def test_the_published_join_key_is_found() -> None:
    assert S.resolve_join_column(["filename", "original_note", "summary"]) == "filename"
    assert S.detect_join_column(["Filename"]) == "Filename"


def test_a_missing_join_key_escalates_instead_of_guessing() -> None:
    for header in (["image_id", "note"], ["data_06691.npz", "note"], []):
        try:
            S.resolve_join_column(header)
        except S.JoinUnresolved as exc:
            assert "Refusing to derive" in str(exc)
            continue
        raise AssertionError(f"a join was invented for header {header}")


# --------------------------------------------------------------------------- #
# D28 escalation document
# --------------------------------------------------------------------------- #
def test_escalation_states_the_halt_and_the_forbidden_shortcuts() -> None:
    body = S.render_escalation(
        dataset_root="/data/FairVLMed",
        directory_names=["Training", "ReadMe"],
        csv_header=["filename", "glaucoma", "race"],
        split_file_present=False,
        notes=["no split column", "split_files.csv missing"],
    )
    assert "HALT" in body
    assert "S1 is halted" in body
    assert "Training" in body and "Validation" in body
    assert "filename" in body
    assert "not* being done" in body or "not being done" in body
    assert "1–7000" in body
    assert "no split column" in body


# --------------------------------------------------------------------------- #
# Read-only probes on synthetic artefacts
# --------------------------------------------------------------------------- #
def _make_zip(path: Path, *, with_splits: bool) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        if with_splits:
            for split in ("Training", "Validation", "Test"):
                archive.writestr(f"Harvard-FairVLMed/{split}/data_00001.npz", b"x" * 512)
        else:
            archive.writestr("Harvard-FairVLMed/data_00001.npz", b"x" * 512)
        archive.writestr("Harvard-FairVLMed/data_summary.csv", "filename,glaucoma,race\n")
    return path


def test_zip_analysis_needs_no_extraction() -> None:
    import tempfile

    from tools.preflight_dataset import analyze_zip

    with tempfile.TemporaryDirectory() as tmp:
        path = _make_zip(Path(tmp) / "dataset.zip", with_splits=True)
        report = analyze_zip(path)
        assert report["entries"] == 4
        assert report["npz_files"] == 3
        assert report["split_directories"] == {
            config.TRAIN: "Harvard-FairVLMed/Training",
            config.VAL: "Harvard-FairVLMed/Validation",
            config.TEST: "Harvard-FairVLMed/Test",
        }
        assert report["npz_counts"] == {config.TRAIN: 1, config.VAL: 1, config.TEST: 1}
        assert report["uncompressed_bytes"] > 0
        assert not any(Path(tmp).glob("*.npz")), "the analysis extracted something"


def test_zip_without_split_dirs_is_reported_as_such() -> None:
    import tempfile

    from tools.preflight_dataset import analyze_zip

    with tempfile.TemporaryDirectory() as tmp:
        report = analyze_zip(_make_zip(Path(tmp) / "flat.zip", with_splits=False))
    assert report["split_directories"] == {}
    assert report["npz_files"] == 1


def test_csv_header_reading_handles_bom_and_crlf() -> None:
    import tempfile

    from tools.preflight_dataset import read_csv_header

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data_summary.csv"
        path.write_bytes("\ufefffilename,glaucoma,race\r\nrow1,0,White\r\n".encode("utf-8"))
        assert read_csv_header(path) == ["filename", "glaucoma", "race"]


def test_tree_analysis_counts_npz_per_split() -> None:
    import tempfile

    from tools.preflight_dataset import analyze_tree

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "FairVLMed"
        for split, count in (("Training", 3), ("Validation", 1), ("Test", 2)):
            folder = root / split
            folder.mkdir(parents=True)
            for index in range(count):
                (folder / f"data_{index:05d}.npz").write_bytes(b"x")
        (root / "data_summary.csv").write_text("filename,use,glaucoma\n", encoding="utf-8")
        report = analyze_tree(root)
    assert report["exists"] is True
    assert report["npz_counts"] == {"Training": 3, "Validation": 1, "Test": 2}
    assert report["csvs"]["data_summary.csv"]["header"][:2] == ["filename", "use"]


# --------------------------------------------------------------------------- #
# End to end: absent vs resolved vs halted
# --------------------------------------------------------------------------- #
def test_preflight_resolves_an_authoritative_layout() -> None:
    import tempfile

    from tools.preflight_dataset import preflight

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "FairVLMed"
        for split in ("Training", "Validation", "Test"):
            (root / split).mkdir(parents=True)
        (root / "data_summary.csv").write_text("filename,use\n", encoding="utf-8")
        (root / "gpt-4_summarized_notes.csv").write_text("filename,note,summary\n", encoding="utf-8")
        report = preflight(roots=[tmp], dataset_root=root)
    assert report["status"] == "split-resolved"
    assert report["split"]["source"] == "directories"
    assert report["join_column"]["column"] == "filename"


def test_preflight_halts_and_writes_the_escalation() -> None:
    import tempfile

    from tools.preflight_dataset import preflight

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "FairVLMed"
        root.mkdir()
        (root / "data_summary.csv").write_text("filename,glaucoma\n", encoding="utf-8")
        escalation = Path(tmp) / "audit" / "split_escalation.md"
        report = preflight(roots=[tmp], dataset_root=root, escalate_path=escalation)
        assert report["status"].startswith("halted")
        assert escalation.is_file(), "D28 requires the escalation document to be written"
        body = escalation.read_text(encoding="utf-8")
        assert "HALT" in body and "S1 is halted" in body
        assert json.dumps(report)[:1] == "{"      # report stays serialisable
        assert not (root / "Training").exists(), "the preflight must not create layout"


def test_preflight_does_not_download_or_extract() -> None:
    import tempfile

    from tools.preflight_dataset import preflight

    with tempfile.TemporaryDirectory() as tmp:
        archive = _make_zip(Path(tmp) / "dataset.zip", with_splits=True)
        before = sorted(p.name for p in Path(tmp).iterdir())
        report = preflight(roots=[tmp], zip_path=archive)
        after = sorted(p.name for p in Path(tmp).iterdir())
    assert before == after, "preflight created files next to the archive"
    assert report["zip"]["npz_files"] == 3
    assert report["split"]["source"] == "directories"


def test_absent_dataset_is_not_a_d28_halt() -> None:
    """An empty machine must not fabricate an escalation document."""
    import tempfile

    import contextlib, io

    from tools.preflight_dataset import main, preflight, render

    with tempfile.TemporaryDirectory() as tmp:
        escalation = Path(tmp) / "audit" / "split_escalation.md"
        report = preflight(roots=[tmp], escalate_path=escalation)
        assert report["status"] == "no-dataset"
        assert not escalation.exists(), "no dataset present yet an escalation was written"
        text = render(report)
        assert "not inspected (dataset absent" in text
        assert "NOT a D28 halt" in " ".join(report["messages"])
        with contextlib.redirect_stdout(io.StringIO()):
            assert main(["--root", tmp, "--escalate", str(escalation)]) == 3
        assert not escalation.exists()


def test_halted_exit_code_is_two_and_resolved_is_zero() -> None:
    import tempfile

    import contextlib, io

    from tools.preflight_dataset import main

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "FairVLMed"
        root.mkdir()
        (root / "data_summary.csv").write_text("filename,glaucoma\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            assert main(["--root", tmp, "--dataset-root", str(root)]) == 2

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "FairVLMed"
        for split in ("Training", "Validation", "Test"):
            (root / split).mkdir(parents=True)
        (root / "data_summary.csv").write_text("filename,use\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            assert main(["--root", tmp, "--dataset-root", str(root)]) == 0


# --------------------------------------------------------------------------- #
# Archive fingerprinting — S1 conditions 4-9, without extracting
# --------------------------------------------------------------------------- #
def _build_archive(path: Path, *, suffix: str = ".npz", drop_last_row: bool = False,
                   splits: bool = True, stored: bool = False) -> Path:
    import zipfile

    shape = {"Training": 4, "Validation": 2, "Test": 3}
    names = [f"data_{n:05d}" for n in range(1, sum(shape.values()) + 1)]
    rows = names[:-1] if drop_last_row else names
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED) as archive:
        counter = iter(names)
        for split, count in shape.items():
            for _ in range(count):
                name = next(counter)
                prefix = f"Harvard-FairVLMed/{split}" if splits else "Harvard-FairVLMed"
                archive.writestr(f"{prefix}/{name}.npz", b"payload " * 8)
        archive.writestr("Harvard-FairVLMed/gpt-4_summarized_notes.csv",
                         "filename,original_note,summary\n" + "".join(
                             f"{r}{suffix},orig,summ\n" for r in rows))
        archive.writestr("Harvard-FairVLMed/data_summary.csv",
                         "filename,race,glaucoma\n" + "".join(f"{r}{suffix},White,0\n" for r in names))
    return path


def test_sha256_streams_the_whole_file() -> None:
    import hashlib
    import tempfile

    from tools.fingerprint_archive import sha256_stream

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "blob.bin"
        payload = bytes(range(256)) * 4096
        path.write_bytes(payload)
        assert sha256_stream(path) == hashlib.sha256(payload).hexdigest()


def test_fingerprint_confirms_a_complete_archive() -> None:
    import tempfile

    from tools.fingerprint_archive import fingerprint

    with tempfile.TemporaryDirectory() as tmp:
        report = fingerprint(_build_archive(Path(tmp) / "dataset.zip"))
    assert report["status"] == "split-resolved"
    assert report["crc"]["ok"] is True and report["crc"]["checked"] == 11   # 9 NPZ + 2 CSV
    assert report["split"]["source"] == "directories"
    assert report["mapping"]["status"] == "verified"
    assert report["mapping"]["column"] == "filename"
    assert report["mapping"]["overall"]["exact_matches"] == 9
    assert all(c["status"] == "complete" for c in report["mapping"]["per_split"].values())
    assert report["zip"]["npz_counts"] == {config.TRAIN: 4, config.VAL: 2, config.TEST: 3}


def test_fingerprint_detects_crc_corruption() -> None:
    import tempfile

    from tools.fingerprint_archive import fingerprint

    with tempfile.TemporaryDirectory() as tmp:
        path = _build_archive(Path(tmp) / "dataset.zip", stored=True)
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0xFF          # flip a byte inside the payload region
        path.write_bytes(bytes(data))
        report = fingerprint(path)
    assert report["status"] == "halted-integrity"
    assert report["crc"]["ok"] is False
    assert report["crc"]["first_bad_entry"], "the offending entry must be named"


def test_stem_relative_mapping_is_ambiguous_not_normalised() -> None:
    import tempfile

    from tools.fingerprint_archive import fingerprint

    with tempfile.TemporaryDirectory() as tmp:
        report = fingerprint(_build_archive(Path(tmp) / "dataset.zip", suffix=""))
    assert report["mapping"]["status"] == "ambiguous-stem-relative"
    assert report["status"] == "halted-mapping-ambiguous"
    assert report["mapping"]["overall"]["exact_matches"] == 0, "values were silently repaired"
    assert report["mapping"]["overall"]["stem_only_matches"] == 9


def test_a_member_without_a_row_is_a_hard_mismatch() -> None:
    import tempfile

    from tools.fingerprint_archive import fingerprint

    with tempfile.TemporaryDirectory() as tmp:
        report = fingerprint(_build_archive(Path(tmp) / "dataset.zip", drop_last_row=True))
    assert report["mapping"]["status"] == "mismatch"
    assert report["status"] == "halted-mapping-mismatch"
    assert report["mapping"]["overall"]["npz_without_row"] == 1
    coverage = report["mapping"]["per_split"]
    assert any(info["status"] == "incomplete" for info in coverage.values())


def test_coverage_is_a_subset_relation_per_split() -> None:
    from tools.fingerprint_archive import verify_coverage

    everything = {"data_1.npz", "data_2.npz"}
    assert verify_coverage(["data_1.npz", "data_2.npz", "spare.npz"], everything)["status"] == "complete"
    partial = verify_coverage(["data_1.npz"], everything)
    assert partial["status"] == "incomplete" and partial["missing"] == 1
    assert verify_coverage([], everything)["annotated"] == 0


def test_fingerprint_writes_only_its_own_report() -> None:
    import tempfile

    from tools.fingerprint_archive import fingerprint, main

    with tempfile.TemporaryDirectory() as tmp:
        path = _build_archive(Path(tmp) / "dataset.zip")
        before = sorted(p.name for p in Path(tmp).iterdir())
        fingerprint(path)
        assert sorted(p.name for p in Path(tmp).iterdir()) == before, "a member was extracted"
        out = Path(tmp) / "reports" / "fp.json"
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            assert main(["--zip", str(path), "--out", str(out), "--skip-crc"]) == 0
        assert (Path(tmp) / "dataset.zip").is_file()
        assert out.is_file() and not any(p.suffix == ".npz" for p in Path(tmp).rglob("*"))


def test_exit_codes_are_zero_two_three() -> None:
    import contextlib
    import io
    import tempfile

    from tools.fingerprint_archive import main

    with tempfile.TemporaryDirectory() as tmp:
        good = _build_archive(Path(tmp) / "good.zip")
        bad = _build_archive(Path(tmp) / "bad.zip", suffix="")
        with contextlib.redirect_stdout(io.StringIO()):
            assert main(["--zip", str(good), "--skip-crc"]) == 0
            assert main(["--zip", str(bad), "--skip-crc"]) == 2
            assert main(["--zip", str(Path(tmp) / "absent.zip")]) == 3


def test_archive_without_split_directories_halts_and_escalates() -> None:
    import contextlib
    import io
    import tempfile

    from tools.fingerprint_archive import main

    with tempfile.TemporaryDirectory() as tmp:
        path = _build_archive(Path(tmp) / "flat.zip", splits=False)
        escalation = Path(tmp) / "audit" / "split_escalation.md"
        with contextlib.redirect_stdout(io.StringIO()):
            assert main(["--zip", str(path), "--skip-crc", "--escalate", str(escalation)]) == 2
        assert escalation.is_file()
        assert "HALT" in escalation.read_text(encoding="utf-8")
