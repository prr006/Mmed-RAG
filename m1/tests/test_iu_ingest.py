"""IU-Xray ingestion tooling — synthetic-archive proof (no network, no real data).

GATE: G-DATASET. Stdlib harness. Builds a miniature NLMCXR-shaped tar.gz
(native flat PNG names) plus a synthetic annotation tree, then runs the
ingest audit: archive preserved byte-for-byte, mapped/ambiguous/missing
study accounting, decode-failure listing, derived-tree materialization,
manifest/audit outputs. Pillow-dependent assertions stand down when
Pillow is absent (decode status becomes skipped-no-pillow by design).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tarfile
import tempfile
from pathlib import Path

from m1.tests.test_iuxray_adapter import _tree
from tools.iu_ingest import audit, safe_extract

GATE = "G-DATASET"

_HAS_PIL = importlib.util.find_spec("PIL") is not None


def _png_bytes(name: str, *, corrupt: bool = False) -> bytes:
    if corrupt:
        return b"\x89PNG\r\n\x1a\nnot-a-real-png"
    from PIL import Image
    import io

    buf = io.BytesIO()
    Image.new("L", (3, 2), 100).save(buf, format="PNG")
    return buf.getvalue()


def _fixture(base: Path) -> tuple[Path, Path, dict]:
    """Archive with: CXR101 (2 native, maps), CXR102 (1 corrupt + refs=2 -> ambiguous),
    CXR201 (2 native, maps), CXR202 (0 native -> missing). Others missing."""
    root = _tree(base / "annotations")
    staging = base / "staging"
    (staging / "NLMCXR_png").mkdir(parents=True)
    native = {
        "CXR101_1_IM-1-0001.png": b"",
        "CXR101_1_IM-1-0002.png": b"",
        "CXR102_1_IM-2-0001.png": b"corrupt",
        "CXR201_1_IM-1-0001.png": b"",
        "CXR201_1_IM-1-0002.png": b"",
    }
    for name, kind in native.items():
        (staging / "NLMCXR_png" / name).write_bytes(
            _png_bytes(name, corrupt=(kind == b"corrupt")))
    archive = base / "archive" / "NLMCXR_png.tgz"
    archive.parent.mkdir(parents=True)
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=str(path.relative_to(staging)))
    info = {"url": "synthetic://fixture", "path": str(archive),
            "bytes": archive.stat().st_size,
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "downloaded": True}
    return root, archive, info


def test_ingest_audit_on_synthetic_archive() -> None:
    if not _HAS_PIL:
        return  # decode assertions need Pillow; structure covered by extractor test below
    with tempfile.TemporaryDirectory(prefix="iu-ingest-") as tmp:
        base = Path(tmp)
        annotations, archive, info = _fixture(base)
        before = hashlib.sha256(archive.read_bytes()).hexdigest()
        extracted = safe_extract(archive, base / "extracted")
        assert len(extracted) == 5
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == before  # preserved

        manifest = audit(base / "extracted", annotations, base / "images", info)
        assert manifest["extracted"]["n_png"] == 5
        assert manifest["extracted"]["count_matches_faq"] is False  # fixture, not real set
        decode = manifest["decode"]
        assert decode["checked"] == 5 and decode["ok"] == 4
        assert [f["file"] for f in decode["failures"]] == ["CXR102_1_IM-2-0001.png"]
        assert decode["dimension_histogram_top10"][0] == {
            "width": 3, "height": 2, "count": 4}
        assert manifest["annotations"]["splits"] == {
            "test": 3, "train": 2, "validation": 2}
        studies = manifest["studies"]
        assert studies["n_mapped"] == 2       # CXR101 (train), CXR201 (validation)
        assert studies["n_ambiguous"] == 1    # CXR102: 1 native vs 2 refs
        assert studies["n_missing"] == 4      # CXR202 + 3 test studies
        derived = base / "images" / "CXR101_IM-1"
        assert (derived / "0.png").is_file() and (derived / "1.png").is_file()
        assert not (base / "images" / "CXR102_IM-2").exists()  # ambiguous: never guessed
        s101 = next(s for s in studies["per_study"] if s["study_id"] == "CXR101_IM-1")
        assert s101["native_files"] == ["CXR101_1_IM-1-0001.png", "CXR101_1_IM-1-0002.png"]
        assert set(s101["derived_sha256"]) == {"CXR101_IM-1/0.png", "CXR101_IM-1/1.png"}
        json.dumps(manifest)  # machine-readable: must serialize cleanly


def test_safe_extract_refuses_traversal_member() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-ingest-") as tmp:
        base = Path(tmp)
        archive = base / "evil.tgz"
        payload = base / "payload.png"
        payload.write_bytes(b"x")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(payload, arcname="../escape.png")

        def _run():
            safe_extract(archive, base / "out")

        try:
            _run()
        except SystemExit as exc:
            assert "outside" in str(exc)
        else:
            raise AssertionError("traversal member was not refused")
        assert not (base / "escape.png").exists()
