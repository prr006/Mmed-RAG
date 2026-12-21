"""Explorer application tests — fixture data layer, API routes, frontend shell.

GATE: G-APP (extends the application gate). Stdlib harness (no pytest).

Covered acceptance points:
* image decode + PNG encode from real (fixture) NPZ bytes;
* records ↔ rankings ↔ labels mapping verified, wrong mappings refused;
* query → ranking → corpus id → filename mapping checked end-to-end;
* evaluation serves recorded files only and recomputes AUROC for consistency;
* metadata hidden by default, shown only on explicit request;
* path-restricted record paths, missing-file and invalid-input HTTP statuses;
* frontend shell ships the disclaimer and all five views;
* frozen fixture bytes are never modified by any read path.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

from app.demo import build_fixture, _npy_bytes
from app.explorer import (
    DISCLAIMER,
    ExplorerInvalid,
    ExplorerNotFound,
    ExplorerService,
    ExplorerUnavailable,
)
from app.png import decode_png_size, encode_grayscale_png, thumbnail_png
from app.settings import Settings, WINDOWS_DEFAULTS, load_settings, SettingsError

GATE = "G-APP"

_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None

_FIXTURE: Path | None = None


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _fixture() -> Path:
    """Shared read-only fixture (built once, 40 records)."""
    global _FIXTURE
    if _FIXTURE is None:
        dest = Path(tempfile.mkdtemp(prefix="m1-app-fx-")) / "demo"
        build_fixture(dest, records=40, seed=7)
        _FIXTURE = dest
    return _FIXTURE


def _copy_fixture() -> Path:
    dest = Path(tempfile.mkdtemp(prefix="m1-app-fxcopy-")) / "demo"
    shutil.copytree(_fixture(), dest)
    return dest


def _service(root: Path, **overrides) -> ExplorerService:
    kwargs: dict = dict(
        dataset_root=str(root),
        records_path=str(root / "records.json"),
        embeddings_path=str(root / "no-such-embeddings.npy"),
        p2_run_dir=str(root / "p2-run"),
        p2_provenance=str(root.parent / "provenance" / "p2_provenance.json"),
        demo_mode=True,
    )
    kwargs.update(overrides)
    return ExplorerService(Settings(**kwargs))


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #
def test_settings_explorer_defaults_and_overrides() -> None:
    settings = load_settings(env={})
    assert settings.dataset_root == WINDOWS_DEFAULTS["dataset_root"]
    assert settings.records_path.endswith("records.json")
    assert settings.p2_run_dir.endswith("p2-full-20261220")
    assert settings.demo_mode is False
    custom = load_settings(
        env={
            "M1_APP_DATASET_ROOT": "/data/ds",
            "M1_APP_P2_RUN": "/data/runs/p2",
            "M1_APP_DEMO": "1",
        }
    )
    assert custom.dataset_root == "/data/ds"
    assert custom.p2_run_dir == "/data/runs/p2"
    assert custom.demo_mode is True
    _raises(SettingsError, match="not a boolean",
            fn=lambda: load_settings(env={"M1_APP_DEMO": "banana"}))
    files = custom.explorer_files()
    assert files["dataset_root"] == "/data/ds"
    assert files["p2_run_dir"] == "/data/runs/p2"


def test_explorer_files_preserves_explicit_empty_paths() -> None:
    """An explicit empty path is an opt-out, never a trigger for defaults.

    Regression: ``explorer_files`` used to fall back to WINDOWS_DEFAULTS for
    every falsy field, so a synthetic fixture passing ``embeddings_path=""``
    silently resolved to the production 10,000-row FairVLMed embeddings file
    on an operator machine (row-count mismatch in dashboard tests).
    """
    settings = Settings(
        dataset_root="/ds",
        records_path="/ds/records.json",
        embeddings_path="",
        p2_run_dir="/runs/p2",
        p2_provenance="",
        p1_run_dir="",
    )
    files = settings.explorer_files()
    assert files["embeddings_path"] == ""      # disabled stays disabled
    assert files["p2_provenance"] == ""
    assert files["p1_run_dir"] == ""
    assert files["dataset_root"] == "/ds"      # non-empty values untouched
    assert files["records_path"] == "/ds/records.json"
    assert files["p2_run_dir"] == "/runs/p2"
    # the explorer consumes "" as disabled, not as a path to probe
    svc = ExplorerService(settings)
    assert svc.files["embeddings_path"] == ""
    assert svc._probe_embeddings_shape() is None


def test_explicit_empty_opt_out_beats_existing_default_file() -> None:
    """Operator-machine simulation: the *default* embeddings path exists and
    is the wrong size; an explicit ``embeddings_path=""`` must still win.

    Regression for three synthetic-fixture dashboard failures seen on a
    Windows checkout: ``explorer_files()`` substituted WINDOWS_DEFAULTS for
    the empty opt-out, the probe then saw the production 10,000-row file, and
    ``_load_records`` refused the row-count mismatch against the fixture.
    """
    root = _fixture()
    fake_default = Path(tempfile.mkdtemp(prefix="m1-app-fakedef-")) / "embeddings.npy"
    fake_default.write_bytes(_npy_bytes("<f4", (10_000, 8), b""))
    import app.settings as settings_mod

    saved = settings_mod.WINDOWS_DEFAULTS["embeddings_path"]
    settings_mod.WINDOWS_DEFAULTS["embeddings_path"] = str(fake_default)
    try:
        svc = _service(root, embeddings_path="")
        assert svc.files["embeddings_path"] == ""
        dash = svc.dashboard()          # must not raise the row-count refusal
        stats = svc.dataset_stats()
        assert dash["embeddings"]["path"] == ""
        assert stats["records_total"] == 40
        assert svc._probe_embeddings_shape() is None
    finally:
        settings_mod.WINDOWS_DEFAULTS["embeddings_path"] = saved


def test_explorer_files_default_resolution_and_env_opt_out() -> None:
    """Loaded-without-overrides → Windows defaults; explicit empty env → empty."""
    loaded = load_settings(env={})
    files = loaded.explorer_files()
    assert files["dataset_root"] == WINDOWS_DEFAULTS["dataset_root"]
    assert files["records_path"] == WINDOWS_DEFAULTS["records_path"]
    assert files["embeddings_path"] == WINDOWS_DEFAULTS["embeddings_path"]
    assert files["p2_run_dir"] == WINDOWS_DEFAULTS["p2_run_dir"]
    assert files["p2_provenance"] == WINDOWS_DEFAULTS["p2_provenance"]
    assert files["p1_run_dir"] == ""            # documented as optional

    # an explicitly empty environment variable disables the knob …
    optout = load_settings(
        env={"M1_APP_EMBEDDINGS": "", "M1_APP_RECORDS": "", "M1_APP_P2_PROVENANCE": ""}
    )
    ofiles = optout.explorer_files()
    assert ofiles["embeddings_path"] == ""
    assert ofiles["records_path"] == ""
    assert ofiles["p2_provenance"] == ""
    # … while unset knobs still take the Windows defaults
    assert ofiles["dataset_root"] == WINDOWS_DEFAULTS["dataset_root"]
    assert ofiles["p2_run_dir"] == WINDOWS_DEFAULTS["p2_run_dir"]

    # a bare Settings carries nothing: no path is invented for it
    bare = Settings().explorer_files()
    assert all(value == "" for value in bare.values())


# --------------------------------------------------------------------------- #
# image decoding + PNG encoding
# --------------------------------------------------------------------------- #
def test_npz_image_decode_matches_written_pixels() -> None:
    pixels = bytes((i * 7 + 3) % 256 for i in range(664 * 512))
    with tempfile.TemporaryDirectory(prefix="m1-app-img-") as tmp:
        path = Path(tmp) / "x.npz"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("slo_fundus.npy", _npy_bytes("|u1", (512, 664), pixels))
            zf.writestr("age.npy", _npy_bytes("<i8", (), struct.pack("<q", 61)))
        from app.npz_image import read_image_member, read_numeric_member

        width, height, got = read_image_member(path, "slo_fundus")
        assert (width, height) == (664, 512)
        assert got == pixels
        assert read_numeric_member(path, "age") == (61,)


def test_npz_image_refuses_wrong_shapes_and_dtypes() -> None:
    from app.npz_image import ImageReadError, read_image_member

    header = "{'descr': '|u1', 'shape': (4, 4), 'fortran_order': True}"
    pad = (64 - (10 + len(header) + 1) % 64) % 64
    header_b = (header + " " * pad + "\n").encode("latin1")
    fortran = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_b)) + header_b + bytes(16)

    with tempfile.TemporaryDirectory(prefix="m1-app-img2-") as tmp:
        path = Path(tmp) / "x.npz"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("f8.npy", _npy_bytes("<f8", (4, 4), bytes(256)))
            zf.writestr("cube.npy", _npy_bytes("|u1", (4, 4, 4), bytes(64)))
            zf.writestr("fort.npy", fortran)

        _raises(ImageReadError, match="not uint8", fn=lambda: read_image_member(path, "f8"))
        _raises(ImageReadError, match="not a 2-D image", fn=lambda: read_image_member(path, "cube"))
        _raises(ImageReadError, match="fortran_order", fn=lambda: read_image_member(path, "fort"))
        _raises(ImageReadError, match="no member", fn=lambda: read_image_member(path, "absent"))


def test_png_roundtrip_and_thumbnail() -> None:
    import zlib

    pixels = bytes((i * 3) % 256 for i in range(8 * 4))
    png = encode_grayscale_png(8, 4, pixels)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert decode_png_size(png) == (8, 4)
    # walk chunks: IHDR, IDAT, IEND with valid CRCs
    offset, idat = 8, b""
    while offset < len(png):
        (length,) = struct.unpack(">I", png[offset:offset + 4])
        kind = png[offset + 4:offset + 8]
        payload = png[offset + 8:offset + 8 + length]
        (crc,) = struct.unpack(">I", png[offset + 8 + length:offset + 12 + length])
        assert crc == zlib.crc32(kind + payload) & 0xFFFFFFFF, f"bad CRC for {kind}"
        if kind == b"IDAT":
            idat += payload
        offset += 12 + length
    raw = zlib.decompress(idat)
    assert len(raw) == 4 * (8 + 1)
    rows = [raw[i * 9 + 1:(i + 1) * 9] for i in range(4)]
    assert b"".join(rows) == pixels
    assert all(raw[i * 9] == 0 for i in range(4))  # filter byte None
    thumb = thumbnail_png(664, 512, bytes(664 * 512))
    assert decode_png_size(thumb) == (332, 256)
    _raises(ValueError, match="pixel buffer", fn=lambda: encode_grayscale_png(3, 3, bytes(5)))


# --------------------------------------------------------------------------- #
# fixture integrity + mapping
# --------------------------------------------------------------------------- #
def test_fixture_mapping_records_rankings_labels() -> None:
    root = _fixture()
    records = json.loads((root / "records.json").read_text())
    assert len(records) == 40
    splits = [r["split"] for r in records]
    assert splits.count("Training") == 28
    assert splits.count("Validation") == 4
    assert splits.count("Test") == 8

    test_rows = {i for i, r in enumerate(records) if r["split"] == "Test"}
    train_rows = {i for i, r in enumerate(records) if r["split"] == "Training"}
    lines = [
        json.loads(line)
        for line in (root / "p2-run" / "rankings.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert lines, "fixture rankings must not be empty"
    by_q: dict[int, list[float]] = {}
    for row in lines:
        assert row["q"] in test_rows, f"query {row['q']} not a test row"
        assert row["r"] in train_rows, f"neighbour {row['r']} not a training row"
        by_q.setdefault(row["q"], []).append(float(row["score"]))
    assert set(by_q) == test_rows, "every test query must have a ranking"
    for scores in by_q.values():
        assert len(scores) == 15
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))

    # labels agree with the NPZ glaucoma members for a sample
    from app.npz_image import read_numeric_member

    corpus = json.loads((root / "p2-run" / "corpus_labels.json").read_text())
    for filename in sorted(corpus)[:5]:
        entry = next(r for r in records if r["filename"] == filename)
        (value,) = read_numeric_member(root / entry["path"], "glaucoma")
        assert value == corpus[filename]


def test_service_query_ranking_mapping_end_to_end() -> None:
    svc = _service(_fixture())
    listing = svc.list_queries(limit=200)
    assert listing["total"] == 8
    first = listing["items"][0]
    assert first["ranked"] is True

    detail = svc.query_detail(first["row"])
    assert detail["filename"] == first["filename"]
    assert detail["split"] == "Test"

    ranking = svc.ranking(first["row"], k=5)
    assert ranking["stored"] == 15
    assert len(ranking["neighbors"]) == 5
    scores = [n["score"] for n in ranking["neighbors"]]
    assert scores == sorted(scores, reverse=True)
    records = json.loads((_fixture() / "records.json").read_text())
    for n in ranking["neighbors"]:
        assert records[n["id"]]["filename"] == n["filename"], "id→filename mapping broken"
        assert n["split"] == "Training"
        assert abs(n["score"] - float(n["score_text"])) < 1e-12
        assert n["thumb_url"] == f"/api/images/{n['id']}?size=thumb"

    # search + windowing stay consistent with the full list
    page1 = svc.list_queries(offset=0, limit=3)
    page2 = svc.list_queries(offset=3, limit=3)
    assert [i["row"] for i in page1["items"] + page2["items"]] == [
        i["row"] for i in listing["items"][:6]
    ]
    hits = svc.list_queries(search="0003")
    assert hits["total"] == 8 and all("0003" in i["filename"] for i in hits["items"])
    assert svc.list_queries(search="no-such-file")["total"] == 0


def test_service_rejects_invalid_rows_and_params() -> None:
    svc = _service(_fixture())
    _raises(ExplorerNotFound, match="no record for row", fn=lambda: svc.record(9999))
    _raises(ExplorerNotFound, match="Training record", fn=lambda: svc.query_detail(0))
    _raises(ExplorerInvalid, match="k must be 1..15", fn=lambda: svc.ranking(32, k=0))
    _raises(ExplorerInvalid, match="limit must be", fn=lambda: svc.list_queries(limit=0))
    _raises(ExplorerInvalid, match="size must be", fn=lambda: svc.image_png(32, size="huge"))

    # missing image file → 404-class refusal (delete after records are cached)
    root = _copy_fixture()
    svc2 = _service(root)
    svc2.list_queries(limit=1)          # warm records
    victim = json.loads((root / "records.json").read_text())[0]
    (root / victim["path"]).unlink()
    _raises(ExplorerNotFound, match="missing", fn=lambda: svc2.image_png(0))


def test_path_traversal_is_refused() -> None:
    root = _copy_fixture()
    records = json.loads((root / "records.json").read_text())
    records[0]["path"] = "../outside.npz"
    (root / "records.json").write_text(json.dumps(records))
    _raises(ExplorerUnavailable, match="outside the dataset root",
            fn=lambda: _service(root).list_queries(limit=1))


def test_wrong_rankings_mapping_is_refused() -> None:
    root = _copy_fixture()
    rankings = root / "p2-run" / "rankings.jsonl"
    bad = rankings.read_text().splitlines()
    bad[0] = json.dumps({"q": 0, "r": 0, "score": "0.5"})  # q=0 is training, not test
    rankings.write_text("\n".join(bad) + "\n")
    svc = _service(root)
    _raises(ExplorerUnavailable, match="not a held-out",
            fn=lambda: svc.list_queries(limit=1))

    # neighbour outside the training split
    root2 = _copy_fixture()
    rankings2 = root2 / "p2-run" / "rankings.jsonl"
    bad2 = rankings2.read_text().splitlines()
    bad2[0] = json.dumps({"q": 32, "r": 32, "score": "0.5"})
    rankings2.write_text("\n".join(bad2) + "\n")
    _raises(ExplorerUnavailable, match="not a training row",
            fn=lambda: _service(root2).list_queries(limit=1))


def test_metric_consistency_mismatch_is_refused() -> None:
    root = _copy_fixture()
    summary_path = root / "p2-run" / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["auroc"] = 0.999999          # lies about the frozen run
    summary_path.write_text(json.dumps(summary))
    svc = _service(root)
    _raises(ExplorerUnavailable, match="consistency check failed",
            fn=lambda: svc.evaluation())


def test_label_file_mismatch_is_refused() -> None:
    root = _copy_fixture()
    labels_path = root / "p2-run" / "test_labels.json"
    labels = json.loads(labels_path.read_text())
    labels["ghost.npz"] = 1              # filename not in records.json
    labels_path.write_text(json.dumps(labels))
    _raises(ExplorerUnavailable, match="not in records.json",
            fn=lambda: _service(root).evaluation())


def test_dashboard_and_evaluation_shapes() -> None:
    svc = _service(_fixture())
    dash = svc.dashboard()
    assert dash["disclaimer"] == DISCLAIMER
    assert dash["demo"] is True
    assert dash["dataset"]["records_total"] == 40
    assert dash["embeddings"]["model"].startswith("RN50-CC12M")
    assert dash["embeddings"]["precision"] == "FP32"
    assert dash["retrieval"]["backend"] == "numpy"
    assert dash["retrieval"]["frozen"] is True
    assert dash["p2"]["present"] is True and dash["p2"]["backend"] == "numpy"
    assert 0.0 <= dash["p2"]["auroc"] <= 1.0
    assert dash["p1"]["present"] is False
    assert dash["limitations"] and len(dash["limitations"]) >= 3

    ev = svc.evaluation()
    p2 = ev["p2"]
    assert p2["present"] is True
    assert p2["n_queries"] == 8
    assert p2["backend"] == "numpy"
    assert p2["consistency"]["performed"] is True and p2["consistency"]["ok"] is True
    assert p2["consistency"]["abs_diff"] <= 1e-12
    assert "SYNTHETIC FIXTURE" in p2["report_md"]
    assert p2["provenance"]["fixture"] is True
    assert ev["p1"]["present"] is False

    stats = svc.dataset_stats()
    assert stats["records_total"] == 40
    assert stats["label_distribution"]["Training"]["labeled"] == 28
    assert "note" in stats["label_distribution"]["Validation"]


def test_metadata_is_hidden_by_default() -> None:
    svc = _service(_fixture())
    quiet = svc.query_detail(32)
    assert "metadata" not in quiet and "glaucoma_label" not in quiet
    loud = svc.query_detail(32, meta=True)
    assert set(loud["metadata"]) == {
        "age", "gender", "race", "ethnicity", "language", "marital_status",
    }
    assert loud["glaucoma_label"] in (0, 1)
    rec_quiet = svc.record_detail(18)
    assert "metadata" not in rec_quiet
    rec_loud = svc.record_detail(18, meta=True)
    assert rec_loud["metadata"]["age"] is not None


# --------------------------------------------------------------------------- #
# metadata: actual FairVLMed schema (text age + int64 codes) vs fixture schema
# --------------------------------------------------------------------------- #
def test_metadata_reads_actual_fairvlmed_schema() -> None:
    """Real Harvard-FairVLMed NPZs: ``age`` is a <U string, the demographic
    fields are int64 category codes, and the marital member is
    ``maritalstatus`` (no underscore). All must decode to meaningful values
    under the API's stable six keys."""
    from app.explorer import META_MEMBERS, decode_record_metadata
    from app.npz_image import ImageReadError, MemberMissing, read_scalar_member

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "data_06691.npz"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("age.npy", _npy_bytes("<U2", (), "62".encode("utf-32-le")))
            zf.writestr("gender.npy", _npy_bytes("<i8", (), struct.pack("<q", 1)))
            zf.writestr("race.npy", _npy_bytes("<i8", (), struct.pack("<q", 0)))
            zf.writestr("ethnicity.npy", _npy_bytes("<i8", (), struct.pack("<q", -1)))
            zf.writestr("language.npy", _npy_bytes("<i8", (), struct.pack("<q", 1)))
            zf.writestr("maritalstatus.npy", _npy_bytes("<i8", (), struct.pack("<q", 1)))
            zf.writestr("glaucoma.npy", _npy_bytes("<i8", (), struct.pack("<q", 1)))

        meta = decode_record_metadata(path)
        # stable API keys — marital_status key preserved for compatibility
        assert set(meta) == set(META_MEMBERS)
        assert meta == {
            "age": 62,               # text age validated to an int, not coerced blindly
            "gender": "Male",        # verified code translation (FairCLIP data dictionary)
            "race": "Asian",
            "ethnicity": "Unknown",  # -1 is documented as Unknown
            "language": "Spanish",
            "marital_status": "Single",  # read from `maritalstatus`, exposed under old key
        }
        # the glaucoma label is NOT part of metadata (it comes from the label store)
        assert "glaucoma" not in meta

        # scalar reader contract: missing member is a distinct, catchable error
        _raises(MemberMissing, match="no member",
                fn=lambda: read_scalar_member(path, "absent"))
        _raises(ImageReadError, match="no member",  # subclass still satisfies old tests
                fn=lambda: read_scalar_member(path, "absent"))
        # non-scalar members are refused, never partially decoded
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("vec.npy", _npy_bytes("<i8", (2,), struct.pack("<qq", 1, 2)))
        _raises(ImageReadError, match="not a scalar",
                fn=lambda: read_scalar_member(path, "vec"))


def test_metadata_preserves_unknown_codes_and_separates_errors() -> None:
    """Undocumented category codes stay raw (never invented meanings);
    invalid ages become explicit error entries quoting the recorded value;
    missing fields stay None — errors and absence are distinguishable."""
    from app.explorer import decode_record_metadata

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "edge.npz"
        with zipfile.ZipFile(path, "w") as zf:
            # non-numeric age → error dict with the raw value quoted
            zf.writestr("age.npy", _npy_bytes(
                "<U7", (), "unknown".encode("utf-32-le")))
            # codes outside the documented tables → preserved as raw ints
            zf.writestr("gender.npy", _npy_bytes("<i8", (), struct.pack("<q", 7)))
            zf.writestr("maritalstatus.npy", _npy_bytes("<i8", (), struct.pack("<q", 250)))
            # race / ethnicity / language absent entirely → None (not errors)
        meta = decode_record_metadata(path)

    assert isinstance(meta["age"], dict) and "error" in meta["age"]
    assert "unknown" in meta["age"]["error"]   # recorded value quoted, not dropped
    assert meta["gender"] == 7                 # unknown code preserved verbatim
    assert meta["marital_status"] == 250       # unknown code preserved verbatim
    assert meta["race"] is None                # missing ≠ decode error
    assert meta["ethnicity"] is None
    assert meta["language"] is None


def test_metadata_age_validation_edges() -> None:
    """Age is validated (integer-like, plausible range) rather than blindly
    coerced; empty values read as 'not recorded'."""
    from app.explorer import decode_record_metadata

    cases = [
        ("62", 62),          # real-dataset text age → int
        (" 41 ", 41),        # whitespace tolerated
        ("250", {"error": True}),      # implausible → error, not a silent pass
        ("sixty", {"error": True}),    # non-numeric → error, not a crash
        ("", None),          # empty → not recorded
    ]
    for age_text, expected in cases:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "age.npz"
            payload = age_text.encode("utf-32-le").ljust(24, b"\x00")
            with zipfile.ZipFile(path, "w") as zf:
                zf.writestr("age.npy", _npy_bytes("<U6", (), payload))
            meta = decode_record_metadata(path)
        value = meta["age"]
        if expected == {"error": True}:
            assert isinstance(value, dict) and "error" in value, (age_text, value)
            assert age_text.strip() in value["error"] or str(int(age_text)) in value["error"]
        else:
            assert value == expected, (age_text, value)

    # numeric (fixture-style) ages are range-checked too
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "numage.npz"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("age.npy", _npy_bytes("<i8", (), struct.pack("<q", 61)))
        assert decode_record_metadata(path)["age"] == 61
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("age.npy", _npy_bytes("<i8", (), struct.pack("<q", 999)))
        bad = decode_record_metadata(path)["age"]
        assert isinstance(bad, dict) and "999" in bad["error"]


def test_metadata_fixture_schema_still_supported() -> None:
    """The demo fixture's storage types (numeric <i8 age, text categories,
    `marital_status` member name) must keep decoding exactly as before."""
    from app.explorer import META_MEMBERS, decode_record_metadata

    root = _fixture()
    records = json.loads((root / "records.json").read_text(encoding="utf-8"))
    meta = decode_record_metadata(root / records[0]["path"])
    assert set(meta) == set(META_MEMBERS)
    assert isinstance(meta["age"], int) and 0 <= meta["age"] <= 120
    assert meta["gender"] in ("Female", "Male", "Other")
    assert isinstance(meta["marital_status"], str) and meta["marital_status"]


def test_reads_never_modify_frozen_fixture() -> None:
    root = _fixture()

    def snapshot() -> dict[str, str]:
        out = {}
        for path in sorted(root.rglob("*")):
            if path.is_file():
                out[str(path.relative_to(root))] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
        for path in sorted((root.parent / "provenance").rglob("*")):
            if path.is_file():
                out[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return out

    before = snapshot()
    svc = _service(root)
    svc.dashboard()
    svc.evaluation()
    svc.list_queries(limit=200)
    svc.ranking(32, k=5)
    svc.image_png(32, size="full")
    svc.image_png(32, size="thumb")
    svc.dataset_items(split="test")
    svc.dataset_stats()
    assert snapshot() == before, "a read path modified fixture bytes"


def test_embeddings_header_cross_check() -> None:
    root = _copy_fixture()
    # (40, 8) matches the 40 records → load succeeds and dashboard sees it
    (root / "emb.npy").write_bytes(_npy_bytes("<f4", (40, 8), bytes(40 * 8 * 4)))
    svc = _service(root, embeddings_path=str(root / "emb.npy"))
    dash = svc.dashboard()
    assert dash["embeddings"]["present"] is True
    assert dash["embeddings"]["shape"] == [40, 8]

    # (10000, 1024) mismatches → refuse rather than serve an unverified mapping
    root2 = _copy_fixture()
    (root2 / "emb.npy").write_bytes(
        _npy_bytes("<f4", (10000, 1024), b"")
    )
    svc2 = _service(root2, embeddings_path=str(root2 / "emb.npy"))
    _raises(ExplorerUnavailable, match="refusing to serve an unverified",
            fn=lambda: svc2.list_queries(limit=1))


# --------------------------------------------------------------------------- #
# HTTP surface (FastAPI optional)
# --------------------------------------------------------------------------- #
def _asgi_get(app, url: str) -> tuple[int, dict, bytes]:
    parts = urlsplit(url)
    scope = {
        "type": "http",
        # spec >= 2.4: FileResponse/StaticFiles stream directly instead of
        # waiting for an http.disconnect our minimal receive() never sends.
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": parts.path,
        "raw_path": parts.path.encode("utf-8"),
        "query_string": parts.query.encode("utf-8"),
        "root_path": "",
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    headers = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    body = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    return start["status"], headers, body


@contextlib.contextmanager
def _isolated_app_env(env: dict[str, str]):
    """Yield with *exactly* ``env`` as the ``M1_APP_*`` environment.

    ``server.create_app`` reads the real environment via ``load_settings()``,
    so every other ``M1_APP_*`` variable in the operator's shell would
    otherwise leak into the fixture app — e.g. a production
    ``M1_APP_DATABASE_URL=postgresql://…`` makes the test attempt a real
    PostgreSQL connection, and a stray ``M1_APP_PORT`` crashes settings
    parsing. All ``M1_APP_*`` keys are removed first; the original
    environment is restored verbatim on exit.
    """
    saved = {k: v for k, v in os.environ.items() if k.startswith("M1_APP_")}
    for key in saved:
        del os.environ[key]
    os.environ.update(env)
    try:
        yield
    finally:
        for key in [k for k in os.environ if k.startswith("M1_APP_")]:
            del os.environ[key]
        os.environ.update(saved)


def _server_app(root: Path):
    from app import server

    env = {
        "M1_APP_DATASET_ROOT": str(root),
        "M1_APP_RECORDS": str(root / "records.json"),
        "M1_APP_EMBEDDINGS": str(root / "no-embeddings.npy"),
        "M1_APP_P2_RUN": str(root / "p2-run"),
        "M1_APP_P2_PROVENANCE": str(root.parent / "provenance" / "p2_provenance.json"),
        "M1_APP_DEMO": "1",
    }
    with _isolated_app_env(env):
        return server.create_app()


def test_http_endpoints_and_errors() -> None:
    if not _HAS_FASTAPI:
        print("fastapi not installed — HTTP route tests skipped")
        return
    app = _server_app(_fixture())

    status, headers, body = _asgi_get(app, "/api/health")
    assert status == 200
    health = json.loads(body)
    assert health["ok"] is True and health["records"] == 40
    assert health["disclaimer"] == DISCLAIMER

    status, _, body = _asgi_get(app, "/api/dashboard")
    assert status == 200 and json.loads(body)["p2"]["auroc"] >= 0.0

    status, _, body = _asgi_get(app, "/api/queries?limit=3")
    assert status == 200 and json.loads(body)["total"] == 8

    status, _, body = _asgi_get(app, "/api/queries/32/ranking?k=5")
    assert status == 200 and len(json.loads(body)["neighbors"]) == 5

    status, _, body = _asgi_get(app, "/api/records/18?meta=1")
    assert status == 200 and "metadata" in json.loads(body)

    status, _, body = _asgi_get(app, "/api/evaluation")
    assert status == 200 and json.loads(body)["p2"]["consistency"]["ok"] is True

    status, _, body = _asgi_get(app, "/api/dataset/stats")
    assert status == 200 and json.loads(body)["records_total"] == 40

    # images: real PNG bytes with the right content type
    status, headers, body = _asgi_get(app, "/api/images/32?size=full")
    assert status == 200
    assert headers["content-type"] == "image/png"
    assert body.startswith(b"\x89PNG\r\n\x1a\n")
    assert decode_png_size(body) == (664, 512)
    status, _, thumb = _asgi_get(app, "/api/images/32?size=thumb")
    assert status == 200 and decode_png_size(thumb) == (332, 256)

    # error statuses
    status, _, body = _asgi_get(app, "/api/queries/99999")
    assert status == 404 and "no record" in json.loads(body)["detail"]
    status, _, body = _asgi_get(app, "/api/queries/0")
    assert status == 404 and "Training" in json.loads(body)["detail"]
    status, _, body = _asgi_get(app, "/api/images/99999")
    assert status == 404
    status, _, body = _asgi_get(app, "/api/queries/32/ranking?k=99")
    assert status == 400 and "k must be" in json.loads(body)["detail"]
    status, _, body = _asgi_get(app, "/api/queries/abc")
    assert status == 422
    status, _, body = _asgi_get(app, "/api/dataset?split=bogus")
    assert status == 400 and "split must be" in json.loads(body)["detail"]
    status, _, body = _asgi_get(app, "/api/records/32?meta=maybe")
    assert status == 400 and "meta must be" in json.loads(body)["detail"]


def test_server_app_ignores_operator_app_env() -> None:
    """Regression: ``_server_app`` inherited every other ``M1_APP_*`` variable.

    On an operator machine the launch environment documented in
    ``docs/APP_GUIDE.md`` (``M1_APP_DATABASE_URL=postgresql://…``, a custom
    port/dataset) leaked through ``load_settings()`` into the fixture app:
    the database URL made ``create_app`` attempt a real PostgreSQL
    connection, an unparsable ``M1_APP_PORT`` crashed settings loading, and
    an unknown ``M1_APP_DATASET`` refused the explorer service. The fixture
    app must now run with exactly its own environment on every machine —
    with FastAPI installed it builds on the in-memory store; without it, it
    raises the named ``m1[app]`` refusal (never a store/connection error).
    """
    from app.api import AppUnavailableError
    from app.db import SqliteResultStore

    hostile = {
        "M1_APP_DATABASE_URL": "postgresql://user:pw@localhost/prod",
        "M1_APP_PORT": "banana",
        "M1_APP_DATASET": "no-such-dataset",
        "M1_APP_HOST": "192.0.2.1",
        "M1_APP_ARTIFACT_ROOT": "/nonexistent-artifacts",
    }
    saved = {k: os.environ.get(k) for k in hostile}
    os.environ.update(hostile)
    try:
        try:
            app = _server_app(_fixture())
        except AppUnavailableError as exc:
            assert "m1[app]" in str(exc)
        else:
            assert isinstance(app.state.store, SqliteResultStore)
            status, _, body = _asgi_get(app, "/api/health")
            assert status == 200 and json.loads(body)["ok"] is True
        # the hostile operator values are restored verbatim, not consumed
        assert os.environ["M1_APP_PORT"] == "banana"
        assert os.environ["M1_APP_DATABASE_URL"] == hostile["M1_APP_DATABASE_URL"]
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_frontend_shell_and_static_assets() -> None:
    static = Path(__file__).resolve().parents[2] / "app" / "static"
    index = (static / "index.html").read_text(encoding="utf-8")
    js = (static / "app.js").read_text(encoding="utf-8")
    css = (static / "styles.css").read_text(encoding="utf-8")

    # the disclaimer must be visible on the shell itself
    assert "Research demonstration only. Not intended for diagnosis" in index
    # exactly four primary destinations, each with its view function
    for view in ("home", "explore", "findings", "about"):
        assert f'data-nav="{view}"' in index, f"nav entry {view} missing"
        assert f"render{view.capitalize()}" in js, f"view function {view} missing"
    for stale in ("dashboard", "explorer", "evaluation", "dataset"):
        assert f'data-nav="{stale}"' not in index, f"stale nav entry {stale}"
    # key API contracts the frontend relies on
    for path in ("/api/health", "/api/dashboard", "/api/queries",
                 "/ranking", "/api/images/", "/api/evaluation",
                 "/api/dataset", "/api/records/"):
        assert path in js, f"frontend never calls {path}"
    # honest research framing in the primary experience
    assert "diagnostic accuracy" in js
    assert "not a diagnosis" in js or "does not mean" in js
    # AUROC is explained as ranking discrimination, with the "correct 64% of
    # the time" misreading explicitly disavowed — never as accuracy
    assert "ranking-discrimination" in js
    assert "randomly selected" in js
    assert "not diagnostic accuracy" in js
    assert "% of the time" in js and "no decision threshold" in js
    # every retrieved image explains why it was retrieved, its score, its
    # stored label, and label agreement with the query
    assert "nearest neighbours" in js
    assert "glaucoma_label" in js
    assert "agrees with your image" in js
    assert "differs from your image" in js
    assert "What this comparison shows" in js
    assert "similarity score" in js or "similarity " in js
    # demo instances mark fixture numbers as synthetic — never as research
    assert "Synthetic demo result" in js
    assert "as recorded" in js
    # metadata tri-state: value / not recorded / decode error, with
    # undocumented category codes preserved verbatim (never invented)
    assert "not recorded" in js
    assert "could not be decoded" in js
    assert "meaning not documented" in js
    # the glaucoma label is framed as the dataset's recorded label, not a diagnosis
    assert "recorded glaucoma label" in js
    assert len(css) > 4000 and ":root" in css and "@media" in css

    if not _HAS_FASTAPI:
        print("fastapi not installed — static HTTP tests skipped")
        return
    app = _server_app(_fixture())
    status, headers, body = _asgi_get(app, "/")
    assert status == 200 and headers["content-type"].startswith("text/html")
    assert b"Research demonstration only" in body
    status, headers, body = _asgi_get(app, "/static/app.js")
    assert status == 200 and b"renderExplore" in body
    status, _, _ = _asgi_get(app, "/static/styles.css")
    assert status == 200


def test_navigation_contract_is_four_destinations_with_legacy_fallback() -> None:
    """The product exposes Home/Explore/Findings/About; old hashes redirect."""
    static = Path(__file__).resolve().parents[2] / "app" / "static"
    index = (static / "index.html").read_text(encoding="utf-8")
    js = (static / "app.js").read_text(encoding="utf-8")

    nav_views = [
        part.split('"', 1)[0]
        for part in index.split('data-nav="')[1:]
    ]
    assert nav_views == ["home", "explore", "findings", "about"], nav_views
    # every destination is a hash route in the shell
    for view in nav_views:
        assert f'href="#/{view}"' in index
    # older bookmarks (pre-redesign) keep working via a redirect map
    legacy = js.split("const LEGACY = {", 1)[1].split("}", 1)[0]
    for old, new in (("dashboard", "home"), ("explorer", "explore"),
                     ("evaluation", "findings"), ("dataset", "explore")):
        assert f"{old}: \"{new}\"" in legacy or f"{old}: '{new}'" in legacy, (old, new)
    # progressive disclosure: technical details exist but behind summaries
    assert "<details" in js and "Technical details" in js
    # the redesign must not surface provenance digests in primary copy:
    # they may appear only inside the technical appendix block
    primary = js.split("async function renderFindings")[0]
    assert "plan_digest" not in primary and "sha256" not in primary.lower()


def test_production_auroc_display_contract() -> None:
    """The production P2 AUROC must display exactly as reported:
    0.643 at three decimals, with the full recorded value preserved
    verbatim from the API — never re-derived or overwritten client-side."""
    recorded = 0.6426764758557276
    assert f"{recorded:.3f}" == "0.643"
    assert str(recorded) == "0.6426764758557276"

    js = (Path(__file__).resolve().parents[2] / "app" / "static" / "app.js") \
        .read_text(encoding="utf-8")
    # the full precision line renders the API value verbatim
    assert "String(p2.auroc)" in js
    # the hero number is the 3-decimal rounding of that same value
    assert "auroc.toFixed(3)" in js
    # no hardcoded research numbers anywhere in the frontend: the recorded
    # AUROC always comes from /api/evaluation (fixtures are marked as demo)
    assert "0.6426764758557276" not in js
    assert "0.643" not in js
