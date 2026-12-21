"""WP-α2 — IU-Xray annotation-only adapter and MetadataSchema N/A.

GATE: G-DATASET. Stdlib harness (no pytest). Synthetic fixtures only: an
upstream-shaped IU-Xray annotation tree (the pinned MMed-RAG ``data/``
layout) is built inside a temp directory with *dummy* image files — no real
images, no downloads, no embeddings, no retrieval. The val fixture rows
deliberately carry the pinned release's mislabelled ``split='train'`` to
prove splits come from file membership, never the raw field.

What is proved: spec validity with explicit ``None`` N/A metadata and the
tie-rule refusals (WP-α1b); split-by-file assignment; raw id / image-ref
preservation in original order; ``report_uid`` semantics; duplicate-id and
cross-split-uid refusals; missing/wrong-file refusals; VQA raw-answer
preservation with yes/no/unknown bucket accounting and join validation;
alignment-pool separation + leak refusal; decoder/label refusals naming the
WP-β seam; synthetic-tree audit; FairVLMed metadata/behaviour unchanged.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path

from m1.dataset import (
    FAIRVLMED,
    IU_XRAY,
    REGISTRY,
    DatasetAdapter,
    DatasetError,
    IUxrayAdapter,
    audit_dataset_sources,
    build_adapter,
    classify_answer,
    validate_dataset_spec,
)
from m1.dataset.spec import SpecValidationError

GATE = "G-DATASET"

_IU_ROOT = "/home/wenhao/Datasets/med/rad/iu_xray/images"
_MIMIC_ROOT = "/home/wenhao/Datasets/med/rad/mimic_cxr/images"

_TRAIN_REL = Path("training/retriever/radiology/radiology_train.json")
_VAL_REL = Path("training/retriever/radiology/radiology_val.json")
_TEST_REPORT_REL = Path("test/report/iuxray_test.json")
_TEST_VQA_REL = Path("test/vqa/iuxray_test.jsonl")
_ALIGN_VQA_REL = Path("training/alignment/radiology/radiology_vqa.json")
_ALIGN_REPORT_REL = Path("training/alignment/radiology/radiology_report.json")


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _iu_row(sid: str, report: str, *, split: str = "train") -> dict:
    return {
        "id": sid,
        "image_path": [f"{sid}/0.png", f"{sid}/1.png"],
        "report": report,
        "image_root": _IU_ROOT,
        "split": split,
    }


def _tree(root: Path) -> Path:
    """Upstream-shaped synthetic tree. Val rows carry the pinned release's
    mislabelled raw split='train' on purpose (WP-α1 trap)."""
    _write_json(root / _TRAIN_REL, [
        _iu_row("CXR101_IM-1", "Train report one."),
        _iu_row("CXR102_IM-2", "Train report two."),
        {   # a MIMIC row sharing the file — must be filtered out, never IU
            "id": "mimic-study-1",
            "image_path": ["mimic-study-1/0.png"],
            "report": "MIMIC report.",
            "image_root": _MIMIC_ROOT,
            "split": "train",
        },
    ])
    _write_json(root / _VAL_REL, [
        _iu_row("CXR201_IM-1", "Validation report one."),   # raw split lies
        _iu_row("CXR202_IM-2", "Validation report two."),
    ])
    _write_json(root / _TEST_REPORT_REL, [
        {"id": "CXR301_IM-1", "image_path": ["CXR301_IM-1/0.png", "CXR301_IM-1/1.png"],
         "report": "Test report one.", "split": "test"},
        {"id": "CXR302_IM-2", "image_path": ["CXR302_IM-2/0.png", "CXR302_IM-2/1.png"],
         "report": "Test report two.", "split": "test"},
        {"id": "CXR303_IM-3", "image_path": ["CXR303_IM-3/0.png", "CXR303_IM-3/1.png"],
         "report": "Test report three (no VQA).", "split": "test"},
    ])
    vqa_rows = [
        {"question_id": 1, "image": "CXR301_IM-1/0.png",
         "question": "Is there cardiomegaly?", "text": "",
         "report": "Test report one.", "answer": "yes"},
        {"question_id": 2, "image": "CXR301_IM-1/0.png",
         "question": "Is there effusion?", "text": "",
         "report": "Test report one.", "answer": "- No"},
        {"question_id": 3, "image": "CXR302_IM-2/0.png",
         "question": "Is there pneumonia?", "text": "",
         "report": "Test report  two.",  # extra space: normalised join must pass
         "answer": "There is no focal consolidation."},
        {"question_id": 4, "image": "CXR302_IM-2/0.png",
         "question": "Is there a fracture?", "text": "",
         "report": "Test report two.", "answer": ""},
    ]
    (root / _TEST_VQA_REL).parent.mkdir(parents=True, exist_ok=True)
    (root / _TEST_VQA_REL).write_text(
        "".join(json.dumps(row) + "\n" for row in vqa_rows), encoding="utf-8"
    )
    _write_json(root / _ALIGN_VQA_REL, [
        {"id": 7, "image": "CXR201_IM-1/0.png", "image_root": _IU_ROOT,
         "question": "q", "answer": "yes", "report": "chosen", "rejected": "rejected"},
    ])
    _write_json(root / _ALIGN_REPORT_REL, [
        {"id": 9, "image": "CXR202_IM-2/0.png", "image_root": _IU_ROOT,
         "report": "Validation report two."},
    ])
    # Dummy image files so the declared container glob has something to see.
    for sid in ("CXR101_IM-1", "CXR301_IM-1"):
        img_dir = root / sid
        img_dir.mkdir(parents=True, exist_ok=True)
        (img_dir / "0.png").write_bytes(b"")
    return root


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Spec: explicit N/A metadata + tie rules (WP-α1b)
# --------------------------------------------------------------------------- #
def test_iu_spec_validates_with_explicit_na_metadata() -> None:
    validate_dataset_spec(IU_XRAY)
    assert IU_XRAY.metadata.age_min is None
    assert IU_XRAY.metadata.age_max is None
    assert IU_XRAY.metadata.codebook_source is None
    assert IU_XRAY.labels == ()
    assert [f.name for f in IU_XRAY.metadata.fields] == ["report_uid", "image_count"]


def test_metadata_na_tie_rules_refuse_mixed_and_missing() -> None:
    # Mixed bounds (one int, one None) — never one-sided N/A.
    mixed = replace(IU_XRAY, metadata=replace(IU_XRAY.metadata, age_min=0))
    _raises(SpecValidationError, lambda: validate_dataset_spec(mixed),
            match="both integers or both None")
    mixed2 = replace(IU_XRAY, metadata=replace(IU_XRAY.metadata, age_max=120))
    _raises(SpecValidationError, lambda: validate_dataset_spec(mixed2),
            match="both integers or both None")
    # Age fields exist (FairVLMed) ⇒ bounds required — None N/A refused.
    no_bounds = replace(
        FAIRVLMED,
        metadata=replace(FAIRVLMED.metadata, age_min=None, age_max=None),
    )
    _raises(SpecValidationError, lambda: validate_dataset_spec(no_bounds),
            match="age")
    # Codebooks exist (FairVLMed) ⇒ source required — None N/A refused.
    no_source = replace(
        FAIRVLMED, metadata=replace(FAIRVLMED.metadata, codebook_source=None)
    )
    _raises(SpecValidationError, lambda: validate_dataset_spec(no_source),
            match="codebook")
    # Empty-string source is not N/A either — must be None or non-empty.
    empty_source = replace(
        IU_XRAY, metadata=replace(IU_XRAY.metadata, codebook_source="")
    )
    _raises(SpecValidationError, lambda: validate_dataset_spec(empty_source),
            match="codebook_source")


def test_fairvlmed_metadata_and_validation_unchanged() -> None:
    validate_dataset_spec(FAIRVLMED)
    assert FAIRVLMED.metadata.age_min == 0
    assert FAIRVLMED.metadata.age_max == 120
    assert FAIRVLMED.metadata.codebook_source  # non-empty, as before
    # Additive N/A relaxation only: no contract-version bump (WP-α1b).
    assert IU_XRAY.contract_version == FAIRVLMED.contract_version


def test_explorer_age_guard_handles_na_without_touching_fairvlmed() -> None:
    from app.explorer import _validate_age

    assert _validate_age("62") == 62            # FairVLMed defaults intact
    assert _validate_age(62) == 62
    assert isinstance(_validate_age("151"), dict)   # out of range → error entry
    na = _validate_age("62", None, None)             # explicit N/A → quoted, not ranged
    assert isinstance(na, dict) and "no age bounds" in na["error"]


# --------------------------------------------------------------------------- #
# Adapter conformance / registry
# --------------------------------------------------------------------------- #
def test_adapter_conforms_capabilities_and_registration() -> None:
    adapter = IUxrayAdapter()
    assert isinstance(adapter, DatasetAdapter)
    assert adapter.spec is IU_XRAY
    assert adapter.capabilities == frozenset(
        {"file-images", "json-annotations", "split-files", "paired-image-text"}
    )
    # WP-β1 claims file-images now that the PIL decoder seam is wired
    # (WP-α2 deliberately left it unclaimed).
    assert REGISTRY.ids() == ("fairvlmed", "iu-xray")
    built = build_adapter("iu-xray")
    assert isinstance(built, IUxrayAdapter)
    # NPZ seams are refused by name for a file-images dataset.
    _raises(DatasetError, lambda: IUxrayAdapter(read_image=lambda p: None),
            match="file_decoder")


# --------------------------------------------------------------------------- #
# Discovery / split resolution (by file, never the raw field)
# --------------------------------------------------------------------------- #
def test_discover_and_resolve_splits_count_by_file() -> None:
    adapter = IUxrayAdapter()
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        found = adapter.discover(root)
        assert found.root == root
        resolution = adapter.resolve_splits(root)
        assert resolution.source == "split_files"
        # Val rows carry raw split='train' in the fixture (pinned trap) yet
        # count as validation; the MIMIC train row is filtered out.
        assert dict(resolution.counts) == {"train": 2, "validation": 2, "test": 3}


# --------------------------------------------------------------------------- #
# Canonical records
# --------------------------------------------------------------------------- #
def test_load_canonical_records_assigns_splits_and_preserves_refs() -> None:
    adapter = IUxrayAdapter()
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        records = adapter.load_canonical_records(root)
        by_id = {r.record_id: r for r in records}
        assert set(by_id) == {
            "CXR101_IM-1", "CXR102_IM-2",           # train (file)
            "CXR201_IM-1", "CXR202_IM-2",           # validation (file, raw lies)
            "CXR301_IM-1", "CXR302_IM-2", "CXR303_IM-3",  # test (file)
        }
        assert by_id["CXR101_IM-1"].split == "train"
        assert by_id["CXR201_IM-1"].split == "validation"
        assert by_id["CXR301_IM-1"].split == "test"
        rec = by_id["CXR101_IM-1"]
        assert rec.image_ref == "CXR101_IM-1/0.png"
        # Both image refs preserved in original order.
        assert rec.texts["images"] == "CXR101_IM-1/0.png\nCXR101_IM-1/1.png"
        assert rec.texts["report"] == "Train report one."
        # report_uid = first token only; image_count from the list length.
        assert rec.metadata["report_uid"].value == "CXR101"
        assert rec.metadata["image_count"].value == 2
        assert rec.labels == {}
        # allow_val=False skips the validation file (D03 mirror).
        no_val = adapter.load_canonical_records(root, allow_val=False)
        assert {r.split for r in no_val} == {"train", "test"}
        assert len(no_val) == 5


def test_load_records_refuses_legacy_view_by_name() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        _raises(DatasetError,
                lambda: IUxrayAdapter().load_records(root),
                match="load_canonical_records")


def test_canonical_load_refuses_cross_split_report_uid() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        # Same CXR uid as a train study, different image token, in val file.
        _write_json(root / _VAL_REL, [_iu_row("CXR101_IM-999", "Leak.")])
        _raises(DatasetError,
                lambda: IUxrayAdapter().load_canonical_records(root),
                match="spans splits")


def test_canonical_load_refuses_duplicate_id() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        _write_json(root / _TEST_REPORT_REL, [
            {"id": "CXR101_IM-1", "image_path": ["CXR101_IM-1/0.png"],
             "report": "Dup.", "split": "test"},
        ])
        _raises(DatasetError,
                lambda: IUxrayAdapter().load_canonical_records(root),
                match="duplicate annotation id")


def test_missing_and_misshapen_annotations_refuse() -> None:
    adapter = IUxrayAdapter()
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        base = Path(tmp)
        _raises(DatasetError, lambda: adapter.load_canonical_records(base / "absent"),
                match="not a directory")
        root = _tree(base / "ds")
        (root / _VAL_REL).unlink()
        _raises(DatasetError, lambda: adapter.load_canonical_records(root),
                match="required annotation file")
        _write_json(root / _VAL_REL, {"not": "a list"})
        _raises(DatasetError, lambda: adapter.load_canonical_records(root),
                match="JSON list")
        _write_json(root / _VAL_REL, [
            {"id": "mimic-only", "image_path": ["x/0.png"], "report": "r",
             "image_root": _MIMIC_ROOT, "split": "train"},
        ])
        _raises(DatasetError, lambda: adapter.load_canonical_records(root),
                match="no IU-Xray rows")


# --------------------------------------------------------------------------- #
# VQA: separate load, raw preserved, explicit buckets
# --------------------------------------------------------------------------- #
def test_classify_answer_buckets() -> None:
    assert classify_answer("yes") == "yes"
    assert classify_answer("Yes.") == "yes"
    assert classify_answer("  YES  ") == "yes"
    assert classify_answer("no") == "no"
    assert classify_answer("- No") == "no"
    assert classify_answer("-no.") == "no"
    assert classify_answer("There is no pneumothorax.") == "unknown"
    assert classify_answer("probably yes") == "unknown"
    assert classify_answer("") == "unknown"
    assert classify_answer(None) == "unknown"
    assert classify_answer("yess") == "unknown"


def test_load_vqa_preserves_raw_and_accounts_buckets() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        records, accounting = IUxrayAdapter().load_vqa(root)
        assert accounting["rows"] == 4
        assert accounting["studies"] == 2
        assert accounting["yes"] == 1
        assert accounting["no"] == 1
        assert accounting["unknown"] == 2
        assert accounting["empty_answers"] == 1
        assert accounting["test_studies_without_vqa"] == ["CXR303_IM-3"]
        by_qid = {r.question_id: r for r in records}
        assert by_qid["1"].answer_raw == "yes" and by_qid["1"].answer_bucket == "yes"
        assert by_qid["2"].answer_raw == "- No" and by_qid["2"].answer_bucket == "no"
        # Free text is preserved verbatim — bucketed unknown, never rewritten.
        assert by_qid["3"].answer_raw == "There is no focal consolidation."
        assert by_qid["3"].answer_bucket == "unknown"
        assert by_qid["4"].answer_raw == "" and by_qid["4"].answer_bucket == "unknown"
        assert by_qid["3"].report_uid == "CXR302"
        assert by_qid["3"].study_key == "CXR302_IM-2"


def test_load_vqa_refuses_orphan_duplicate_and_mismatch() -> None:
    adapter = IUxrayAdapter()
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        vqa_path = root / _TEST_VQA_REL
        good = vqa_path.read_text(encoding="utf-8")

        def _rewrite(rows) -> None:
            vqa_path.write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )

        rows = [json.loads(line) for line in good.splitlines() if line.strip()]
        orphan = dict(rows[0], question_id=99, image="CXR999_IM-1/0.png")
        _rewrite(rows + [orphan])
        _raises(DatasetError, lambda: adapter.load_vqa(root), match="no report-test record")

        dup = dict(rows[0])  # same question_id again
        _rewrite(rows + [dup])
        _raises(DatasetError, lambda: adapter.load_vqa(root), match="duplicate question_id")

        mismatch = dict(rows[0], question_id=100, report="Different report text.")
        _rewrite(rows + [mismatch])
        _raises(DatasetError, lambda: adapter.load_vqa(root), match="differs from report-test")

        not_listed = dict(rows[0], question_id=101, image="CXR301_IM-1/9.png")
        _rewrite(rows + [not_listed])
        _raises(DatasetError, lambda: adapter.load_vqa(root), match="not among report-test images")


# --------------------------------------------------------------------------- #
# Alignment pool: separate, validation-derived, leak-refusing
# --------------------------------------------------------------------------- #
def test_alignment_pool_loads_separately_with_provenance() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        records, accounting = IUxrayAdapter().load_alignment_pool(root)
        assert accounting["studies"] == 2
        assert accounting["records"] == 2
        assert {r.study_key for r in records} == {"CXR201_IM-1", "CXR202_IM-2"}
        assert {r.raw_id for r in records} == {7, 9}  # raw alignment ids preserved
        # Pool never leaks into canonical records: canonical test IDs are the
        # report-test file's, and validation IDs come from the val file only.
        canonical = IUxrayAdapter().load_canonical_records(root)
        assert {r.record_id for r in canonical if r.split == "test"} == {
            "CXR301_IM-1", "CXR302_IM-2", "CXR303_IM-3"
        }


def test_alignment_pool_refuses_outside_val_and_test_leak() -> None:
    adapter = IUxrayAdapter()
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        # Study in neither val nor test → outside-validation refusal.
        _write_json(root / _ALIGN_VQA_REL, [
            {"id": 1, "image": "CXR777_IM-1/0.png", "image_root": _IU_ROOT},
        ])
        _raises(DatasetError, lambda: adapter.load_alignment_pool(root),
                match="outside the validation split")
        # Study present in BOTH val and test files (defence in depth) →
        # test-intersection refusal.
        _write_json(root / _TEST_REPORT_REL, [
            {"id": "CXR201_IM-1", "image_path": ["CXR201_IM-1/0.png"],
             "report": "Validation report one.", "split": "test"},
        ])
        _write_json(root / _ALIGN_VQA_REL, [
            {"id": 1, "image": "CXR201_IM-1/0.png", "image_root": _IU_ROOT},
        ])
        _raises(DatasetError, lambda: adapter.load_alignment_pool(root),
                match="intersect the test split")


# --------------------------------------------------------------------------- #
# Image / label refusals and the WP-β decoder seam
# --------------------------------------------------------------------------- #
def test_image_and_label_operations_refuse_by_name() -> None:
    adapter = IUxrayAdapter()
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        _raises(DatasetError, lambda: adapter.read_image(root / "CXR101_IM-1" / "0.png"),
                match="no file decoder wired")
        _raises(DatasetError, lambda: adapter.image_provider(root),
                match="no file decoder wired")
        _raises(DatasetError, lambda: adapter.read_metadata(root),
                match="load_canonical_records")
        _raises(DatasetError, lambda: adapter.read_label(root), match="no labels")
        _raises(DatasetError, lambda: adapter.read_sidecar_labels(root),
                match="no labels")


def test_file_decoder_seam_builds_provider_when_wired() -> None:
    seen: list[Path] = []

    def fake_decoder(path: Path):
        seen.append(path)
        return ("decoded", path.name)

    adapter = IUxrayAdapter(file_decoder=fake_decoder)
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = Path(tmp)
        img = root / "img.png"
        img.write_bytes(b"x")
        assert adapter.read_image(img) == ("decoded", "img.png")
        provider = adapter.image_provider(root)
        assert provider.spec.dataset_id == "iu-xray"
        _raises(DatasetError, lambda: adapter.image_provider(),
                match="root=")


# --------------------------------------------------------------------------- #
# Synthetic-tree audit (annotations present; container declared)
# --------------------------------------------------------------------------- #
def test_audit_on_synthetic_tree() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-a2-") as tmp:
        root = _tree(Path(tmp) / "ds")
        receipt = audit_dataset_sources(IUxrayAdapter(), root)
        assert receipt.dataset_id == "iu-xray", receipt
        assert dict(receipt.split_counts or {}) == {
            "train": 2, "validation": 2, "test": 3,
        }, receipt
        names = {check.name for check in receipt.checks}
        assert any("annotation" in name for name in names), receipt
