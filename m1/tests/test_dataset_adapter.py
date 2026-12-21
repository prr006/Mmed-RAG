"""Phase 2 Stage 2 — DatasetAdapter protocol and the FairVLMed adapter.

GATE: G-DATASET. Stdlib harness (no pytest). Synthetic fixtures only: a
FairVLMed-shaped tree (split dirs, ``data_summary.csv``, ``split_files.csv``,
NPZ records) is built inside a temp directory. Nothing here reads, writes or
regenerates research artifacts, embeddings, rankings, provenance or real
data, and nothing downloads anything.

What is proved: protocol conformance and capabilities; discovery; D28/U4
split-and-join resolution with its refusals; record loading through the
canonical S2 reader (CSV bridge); injected image/metadata decode (D21 —
including an AST guard that ``m1/dataset`` never imports ``app``); label
access from NPZ containers and JSON sidecars with never-guess semantics.
"""

from __future__ import annotations

import ast
import csv
import json
import struct
import tempfile
import zipfile
from pathlib import Path

from app.demo import _npy_bytes
from m1.data.schema import ReservedSplitError
from m1.data.source import JoinUnresolved, SplitUnresolved
from m1.dataset import (
    FAIRVLMED,
    DatasetAdapter,
    DatasetError,
    FairVLMedAdapter,
)

GATE = "G-DATASET"

HEADER = [
    "filename", "note", "use", "glaucoma",
    "gender", "race", "ethnicity", "language",
]
ROWS = [
    ["data_00001.npz", 'note, with "comma"\nand newline', "Training",
     "yes", "Male", "Asian", "non-Hispanic", "English"],
    ["data_00002.npz", "plain", "Validation",
     "no", "Female", "White", "Hispanic", "Spanish"],
    ["data_00003.npz", "plain", "Test",
     "yes", "Male", "Black", "Unknown", "Other"],
]


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _tree(
    root: Path,
    *,
    split_dirs: tuple[str, ...] = ("Training", "Validation", "Test"),
    annotation: bool = True,
    split_files: bool = False,
    header: list[str] | None = None,
    rows: list[list[str]] | None = None,
) -> Path:
    """Build a synthetic FairVLMed-shaped dataset tree (stdlib only)."""
    root.mkdir(parents=True, exist_ok=True)
    for name in split_dirs:
        (root / name).mkdir(exist_ok=True)
    if annotation:
        _write_csv(root / "annotations" / "data_summary.csv",
                   header or HEADER, rows if rows is not None else ROWS)
    if split_files:
        _write_csv(
            root / "split_files.csv",
            ["filename", "split"],
            [[row[0], row[2].lower()] for row in (rows if rows is not None else ROWS)],
        )
    return root


def _record_npz(
    path: Path,
    *,
    glaucoma: int | None = 1,
    gender: int | None = None,
    image: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        if image:
            pixels = bytes((i * 7 + 3) % 256 for i in range(664 * 512))
            zf.writestr("slo_fundus.npy", _npy_bytes("|u1", (512, 664), pixels))
        if glaucoma is not None:
            zf.writestr("glaucoma.npy",
                        _npy_bytes("<i8", (), struct.pack("<q", glaucoma)))
        if gender is not None:
            zf.writestr("gender.npy",
                        _npy_bytes("<i8", (), struct.pack("<q", gender)))


# --------------------------------------------------------------------------- #
# Protocol, capabilities
# --------------------------------------------------------------------------- #
def test_adapter_conforms_to_protocol_and_declares_capabilities() -> None:
    adapter = FairVLMedAdapter()
    assert isinstance(adapter, DatasetAdapter)
    assert adapter.spec is FAIRVLMED
    assert adapter.capabilities == frozenset(
        {
            "npz",
            "csv-annotations",
            "split-dirs",
            "split-files",
            "in-npz-labels",
            "sidecar-labels",
        }
    )
    # WP-α2 registers IU-Xray (annotation-only) alongside FairVLMed
    # (production); ids() is sorted and refuses unknown ids by name.
    from m1.dataset import REGISTRY
    assert REGISTRY.ids() == ("fairvlmed", "iu-xray")


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def test_discover_reports_the_tree() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        _record_npz(root / "Training" / "data_00001.npz")
        _record_npz(root / "Test" / "data_00003.npz", glaucoma=0)
        found = adapter.discover(root)
        assert found.root == root
        assert found.split_dirs == ("Test", "Training", "Validation", "annotations")
        assert [p.name for p in found.csv_files] == ["data_summary.csv"]
        assert found.npz_count == 2


def test_discover_refuses_missing_root() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        _raises(DatasetError,
                lambda: adapter.discover(Path(tmp) / "absent"),
                match="not a directory")


# --------------------------------------------------------------------------- #
# Split resolution (D28) + join (U4)
# --------------------------------------------------------------------------- #
def test_resolve_splits_prefers_directories_and_reports_join() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        found = adapter.resolve_splits(root)
        assert found.source == "directories"
        assert found.join_column == "filename"
        assert found.counts == {}
        # detail lists the directory names exactly as found on disk
        detail = found.detail.lower()
        assert "training" in detail and "validation" in detail and "test" in detail


def test_resolve_splits_falls_back_to_split_files() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        root = _tree(Path(tmp) / "ds", split_dirs=(), split_files=True)
        found = adapter.resolve_splits(root)
        assert found.source == "split_files"
        assert found.detail == "split_files.csv with 3 rows"
        assert found.join_column == "filename"   # still resolved from the CSV


def test_resolve_splits_uses_annotation_column_last() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        root = _tree(Path(tmp) / "ds", split_dirs=("images",))
        found = adapter.resolve_splits(root)
        assert found.source == "data_summary_column"
        assert found.join_column == "filename"


def test_resolve_splits_refuses_without_authoritative_evidence() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        root = _tree(Path(tmp) / "ds",
                     split_dirs=("images",), annotation=False)
        _raises(SplitUnresolved, lambda: adapter.resolve_splits(root),
                match="no authoritative split source")


def test_resolve_splits_refuses_missing_join_column() -> None:
    """U4: a header without an authoritative join key is an escalation."""
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        root = _tree(
            Path(tmp) / "ds",
            header=["id", "use", "glaucoma"],
            rows=[["7", "Training", "1"]],
        )
        _raises(JoinUnresolved, lambda: adapter.resolve_splits(root),
                match="authoritative NPZ -> annotation key")


# --------------------------------------------------------------------------- #
# Records — CSV bridge through the canonical S2 reader
# --------------------------------------------------------------------------- #
def test_load_records_from_csv_through_canonical_reader() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        before = sorted(p.relative_to(root) for p in root.rglob("*"))
        records = adapter.load_records(root)
        after = sorted(p.relative_to(root) for p in root.rglob("*"))
        assert before == after, "load_records must not write inside the tree"

    # the newline+comma note row parsed as ONE record (csv-aware, not split)
    assert len(records) == 3
    assert [r.split for r in records] == ["training", "validation", "test"]
    assert [r.glaucoma for r in records] == [1, 0, 1]      # yes/no → 1/0
    assert records[0].gender == "Male"
    assert records[1].ethnicity == "Hispanic"
    # id seeded from the join column, normalised by the canonical reader
    assert records[0].item_id == 1
    assert records[2].item_id == 3
    # provenance names the real dataset file, not the bridge's temp document
    assert records[0].source_file.endswith("data_summary.csv")
    assert records[0].report is None and records[0].gpt4_summary is None


def test_load_records_can_refuse_reserved_split() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        assert len(adapter.load_records(root, allow_val=True)) == 3
        _raises(ReservedSplitError,
                lambda: adapter.load_records(root, allow_val=False),
                match="reserved split")


def test_load_records_refuses_missing_annotation() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        root = _tree(Path(tmp) / "ds", annotation=False)
        exc = _raises(DatasetError, lambda: adapter.load_records(root),
                      match="no annotation file")
        assert "data_summary.csv" in str(exc)


def test_load_records_refuses_undocumented_label_token() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        rows = [list(row) for row in ROWS]
        rows[0][3] = "maybe"
        root = _tree(Path(tmp) / "ds", rows=rows)
        _raises(DatasetError, lambda: adapter.load_records(root),
                match="refusing to guess")


# --------------------------------------------------------------------------- #
# Image + metadata decode — injected only (D21)
# --------------------------------------------------------------------------- #
def test_read_image_requires_injection_then_uses_spec_member() -> None:
    bare = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        npz = Path(tmp) / "rec.npz"
        _record_npz(npz, image=True)

        exc = _raises(DatasetError, lambda: bare.read_image(npz),
                      match="no image reader injected")
        assert "D21" in str(exc)

        seen: list[tuple[Path, str]] = []

        def fake_reader(path: Path, member: str) -> str:
            seen.append((path, member))
            return "PIXELS"

        injected = FairVLMedAdapter(read_image=fake_reader)
        assert injected.read_image(npz) == "PIXELS"
        assert seen == [(npz, "slo_fundus")]          # member comes from the spec

        from app.npz_image import read_image_member
        real = FairVLMedAdapter(read_image=read_image_member)
        width, height, pixels = real.read_image(npz)
        assert (width, height) == (664, 512)
        assert len(pixels) == 664 * 512

        _raises(DatasetError, lambda: injected.read_image(Path(tmp) / "absent.npz"),
                match="does not exist")


def test_read_metadata_requires_injection_then_decodes_six_keys() -> None:
    bare = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        npz = Path(tmp) / "rec.npz"
        _record_npz(npz, glaucoma=None, gender=1)

        exc = _raises(DatasetError, lambda: bare.read_metadata(npz),
                      match="no metadata decoder injected")
        assert "D21" in str(exc)

        from app.explorer import decode_record_metadata
        injected = FairVLMedAdapter(decode_metadata=decode_record_metadata)
        result = injected.read_metadata(npz)
        assert set(result) == {
            "age", "gender", "race", "ethnicity", "language", "marital_status",
        }
        assert result["gender"] == "Male"     # verified codebook translation
        assert result["age"] is None          # absent member = "not recorded"

        # undocumented code is preserved raw, never guessed
        edge = Path(tmp) / "edge.npz"
        _record_npz(edge, glaucoma=None, gender=7)
        assert injected.read_metadata(edge)["gender"] == 7


# --------------------------------------------------------------------------- #
# Labels — NPZ container and JSON sidecar
# --------------------------------------------------------------------------- #
def test_read_label_translates_preserves_and_refuses() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        positive = Path(tmp) / "pos.npz"
        negative = Path(tmp) / "neg.npz"
        edge = Path(tmp) / "edge.npz"
        unlabelled = Path(tmp) / "none.npz"
        _record_npz(positive, glaucoma=1)
        _record_npz(negative, glaucoma=0)
        _record_npz(edge, glaucoma=7)          # undocumented code
        _record_npz(unlabelled, glaucoma=None)

        got = adapter.read_label(positive)
        assert got is not None
        assert (got.name, got.code, got.meaning, got.source) == (
            "glaucoma", 1, "Glaucoma", "npz:glaucoma",
        )
        assert adapter.read_label(negative).meaning == "Non-Glaucoma"

        raw = adapter.read_label(edge)
        assert raw is not None and raw.code == 7 and raw.meaning is None

        assert adapter.read_label(unlabelled) is None   # not labelled in this release

        _raises(DatasetError, lambda: adapter.read_label(positive, "diabetes"),
                match="no label")

        # a multi-valued member is not a record label
        wide = Path(tmp) / "wide.npz"
        with zipfile.ZipFile(wide, "w") as zf:
            zf.writestr("glaucoma.npy",
                        _npy_bytes("<i8", (2,), struct.pack("<qq", 0, 1)))
        _raises(DatasetError, lambda: adapter.read_label(wide),
                match="must be a scalar")


def test_read_sidecar_labels_translates_and_refuses() -> None:
    adapter = FairVLMedAdapter()
    with tempfile.TemporaryDirectory(prefix="m1-ds2-") as tmp:
        sidecar = Path(tmp) / "test_labels.json"
        sidecar.write_text(
            json.dumps({"data_00001.npz": 1, "data_00002.npz": 0,
                        "data_00009.npz": 7}),
            encoding="utf-8",
        )
        got = adapter.read_sidecar_labels(sidecar)
        assert got["data_00001.npz"].meaning == "Glaucoma"
        assert got["data_00002.npz"].meaning == "Non-Glaucoma"
        assert got["data_00009.npz"].meaning is None      # raw code preserved
        assert got["data_00009.npz"].code == 7
        assert got["data_00001.npz"].source == "sidecar:test_labels.json"

        bad_bool = Path(tmp) / "bool.json"
        bad_bool.write_text(json.dumps({"a.npz": True}), encoding="utf-8")
        _raises(DatasetError, lambda: adapter.read_sidecar_labels(bad_bool),
                match="integer code")

        empty = Path(tmp) / "empty.json"
        empty.write_text("{}", encoding="utf-8")
        _raises(DatasetError, lambda: adapter.read_sidecar_labels(empty),
                match="non-empty object")

        _raises(DatasetError,
                lambda: adapter.read_sidecar_labels(Path(tmp) / "absent.json"),
                match="does not exist")


# --------------------------------------------------------------------------- #
# Annotation contract + D21 dependency-inversion guard
# --------------------------------------------------------------------------- #
def test_annotation_columns_matches_contract() -> None:
    adapter = FairVLMedAdapter()
    contract = adapter.annotation_columns()
    assert contract.id_columns == ("id", "image_id", "img_id")
    assert contract.split_columns == ("use", "split")
    from m1.data import source
    assert contract.join_columns == source.JOIN_COLUMN_CANDIDATES
    assert contract.label_columns == ("glaucoma",)
    assert contract.text_columns == ("report", "gpt4_summary")
    assert contract.demographic_columns == FAIRVLMED.eval.subgroup_keys


def test_m1_dataset_never_imports_app() -> None:
    """D21: the dataset package must stay application-independent (AST)."""
    import m1.dataset
    package = Path(m1.dataset.__file__).parent
    offenders: list[str] = []
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                if name == "app" or name.startswith("app."):
                    offenders.append(f"{path.name}:{node.lineno} imports {name}")
    assert offenders == [], f"D21 violation: {offenders}"
