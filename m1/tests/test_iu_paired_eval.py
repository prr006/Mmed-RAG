"""WP-β2 — IU-Xray paired image→report retrieval evaluator.

GATE: G-DATASET. Stdlib harness (no pytest). Synthetic data only: a small
upstream-shaped annotation tree (reusing the WP-α2 fixture builder with
twin-structured test reports), hand-computable 2-D vectors, and — when
Pillow is present — tiny generated PNGs fed through a deterministic fake
encoder. No real images, no real embeddings, no trained anything, no VQA
answers are read or tuned against.

Protocol under test (see ``m1.experiment.iu_paired``): train-only corpus;
queries = test studies; relevance = verbatim-text twins in the scored
corpus; modes first/second/mean compared side by side; deterministic
score-desc/id-asc ordering; missing vectors excluded+listed, present-but-
invalid vectors refuse; leakage guards for corpus/query overlap,
validation contamination, alignment-pool intersection, duplicate ids, and
self-retrieval; full provenance; byte-identical reruns.
"""

from __future__ import annotations

import importlib.util
import json
import math
import tempfile
from pathlib import Path

from m1.dataset import IUxrayAdapter
from m1.dataset.iuxray import IU_XRAY
from m1.dataset.records import CanonicalRecord, MetadataValue, canonicalize_rows
from m1.experiment.iu_paired import (
    IuPairedError,
    evaluate_iu_paired,
    write_iu_paired_artifacts,
)
from m1.tests.test_iuxray_adapter import _TEST_REPORT_REL, _tree, _write_json

GATE = "G-DATASET"

_HAS_PIL = importlib.util.find_spec("PIL") is not None


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _records(root: Path):
    """Canonical records whose test reports form known twins.

    Train: CXR101_IM-1 "Train report one.", CXR102_IM-2 "Train report two."
    Test:  CXR301_IM-1 == train-1 text (twin), CXR302_IM-2 unique,
           CXR303_IM-3 == train-2 text (twin). Validation: CXR201/202.
    """
    _tree(root)
    _write_json(root / _TEST_REPORT_REL, [
        {"id": "CXR301_IM-1", "image_path": ["CXR301_IM-1/0.png", "CXR301_IM-1/1.png"],
         "report": "Train report one.", "split": "test"},
        {"id": "CXR302_IM-2", "image_path": ["CXR302_IM-2/0.png", "CXR302_IM-2/1.png"],
         "report": "Unique test report.", "split": "test"},
        {"id": "CXR303_IM-3", "image_path": ["CXR303_IM-3/0.png", "CXR303_IM-3/1.png"],
         "report": "Train report two.", "split": "test"},
    ])
    return IUxrayAdapter().load_canonical_records(root)


def _vectors(twin_b_first=(0.0, 1.0)):
    text = {"CXR101_IM-1": [1.0, 0.0], "CXR102_IM-2": [0.0, 1.0]}
    image = {
        "CXR301_IM-1/0.png": [1.0, 0.0],   # first view nails its twin (CXR101)
        "CXR301_IM-1/1.png": [0.0, 1.0],   # second view points at CXR102
        "CXR302_IM-2/0.png": [1.0, 1.0],   # no-twin query
        "CXR302_IM-2/1.png": [1.0, 1.0],
        "CXR303_IM-3/0.png": list(twin_b_first),  # first view nails its twin (CXR102)
        # CXR303_IM-3/1.png deliberately absent -> second/mean exclusions
    }
    return text, image


def _evaluate(records, *, text=None, image=None, **kw):
    t, i = _vectors()
    return evaluate_iu_paired(
        records,
        text_vectors=text if text is not None else t,
        image_vectors=image if image is not None else i,
        encoder_id="synthetic-test-encoder v0",
        code_revision="test-rev-000",
        **kw,
    )


# --------------------------------------------------------------------------- #
# Modes, metrics, tie-breaking
# --------------------------------------------------------------------------- #
def test_three_modes_metrics_and_deterministic_tiebreak() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        records = _records(Path(tmp) / "ds")
        result = _evaluate(records)
        modes = result.summary["modes"]

        # first view: CXR301->rank1 (CXR101), CXR303->rank1 (CXR102).
        first = modes["first"]
        assert first["n_scored"] == 3 and first["n_scored_with_twin"] == 2
        assert first["recall_at_1"] == 1.0 and first["recall_at_10"] == 1.0
        assert first["mrr_at_10"] == 1.0 and first["median_first_twin_rank"] == 1

        # second view: CXR301's first twin (CXR101) ranks 2nd; CXR303 excluded.
        second = modes["second"]
        assert second["recall_at_1"] == 0.0 and second["recall_at_5"] == 1.0
        assert second["mrr_at_10"] == 0.5 and second["median_first_twin_rank"] == 2
        assert second["exclusions"] == {"missing_second_view_vector": ["CXR303_IM-3"]}

        # mean view: CXR301 mean ties both corpus studies at cos=1/sqrt(2);
        # tie-break id-asc puts CXR101_IM-1 first -> twin rank 1.
        mean = modes["mean"]
        assert mean["recall_at_1"] == 1.0
        assert mean["exclusions"] == {"missing_view_vector": ["CXR303_IM-3"]}
        row301 = next(r for r in result.per_query
                      if r["mode"] == "mean" and r["query_study_id"] == "CXR301_IM-1")
        assert [sid for sid, _ in row301["ranking"]] == ["CXR101_IM-1", "CXR102_IM-2"]
        assert math.isclose(row301["ranking"][0][1], 1 / math.sqrt(2), rel_tol=0, abs_tol=1e-12)
        assert row301["ranking"][0][1] == row301["ranking"][1][1]  # exact tie

        # The no-twin query is scored, ranked, and excluded from twin metrics.
        row302 = next(r for r in result.per_query
                      if r["mode"] == "first" and r["query_study_id"] == "CXR302_IM-2")
        assert row302["scored"] is True and row302["first_twin_rank"] is None
        assert row302["twins_in_scored_corpus"] == []

        # Twin disclosure is part of the summary, with the pinned-release note.
        # F1: train-only figure is 236/590; 274/590 is train∪validation.
        disclosure = result.summary["twin_disclosure"]
        assert disclosure["n_queries_with_twin_in_scored_corpus"] == 2
        assert disclosure["query_ids_with_twin"] == ["CXR301_IM-1", "CXR303_IM-3"]
        assert "236/590" in disclosure["note"]
        assert "274/590" in disclosure["note"]
        assert "train\u222avalidation" in disclosure["note"]
        # F2: explicit denominators over the full test set (3 studies).
        assert disclosure["n_test_studies_total"] == 3
        assert disclosure["n_with_train_split_twin"] == 2
        assert disclosure["query_ids_with_train_split_twin"] == [
            "CXR301_IM-1", "CXR303_IM-3"]
        assert disclosure["n_without_train_split_twin"] == 1
        assert disclosure["twin_coverage_train_split"] == 2 / 3
        assert disclosure["twin_coverage_scored_corpus"] == 2 / 3
        assert "fraction_of_test_studies_with_twin" not in disclosure
        # F2 per-mode: eligible denominator + missing-vector twin exclusions.
        assert first["n_twin_eligible_queries"] == 2
        assert first["twin_eligible_excluded_query_ids"] == []
        assert first["metric_denominator_n_scored_with_twin"] == 2
        assert second["n_twin_eligible_queries"] == 2
        assert second["twin_eligible_excluded_query_ids"] == ["CXR303_IM-3"]
        assert second["metric_denominator_n_scored_with_twin"] == 1
        assert mean["twin_eligible_excluded_query_ids"] == ["CXR303_IM-3"]
        assert mean["metric_denominator_n_scored_with_twin"] == 1


def test_missing_corpus_vector_excludes_and_discloses() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        records = _records(Path(tmp) / "ds")
        text, image = _vectors()
        del text["CXR102_IM-2"]            # CXR303's only twin lacks a vector
        result = _evaluate(records, text=text, image=image)
        corpus = result.summary["corpus"]
        assert corpus["n_scored_studies"] == 1
        assert corpus["excluded_missing_text_vector"] == ["CXR102_IM-2"]
        disclosure = result.summary["twin_disclosure"]
        assert disclosure["queries_whose_twins_all_lacked_vectors"] == ["CXR303_IM-3"]
        assert disclosure["n_queries_with_twin_in_scored_corpus"] == 1


# --------------------------------------------------------------------------- #
# Leakage / identity guards
# --------------------------------------------------------------------------- #
def test_alignment_pool_intersection_refuses() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        records = _records(Path(tmp) / "ds")
        _raises(IuPairedError,
                lambda: _evaluate(records, alignment_study_ids={"CXR101_IM-1"}),
                match="LEAKAGE")
        _raises(IuPairedError,
                lambda: _evaluate(records, alignment_study_ids={"CXR301_IM-1"}),
                match="LEAKAGE")
        # Same report_uid as a query/corpus study, different study key: refuses.
        _raises(IuPairedError,
                lambda: _evaluate(records, alignment_study_ids={"CXR301_IM-77"}),
                match="LEAKAGE")
        # An alignment uid touching only validation is the legitimate pool
        # shape (validation-derived) and must NOT refuse.
        ok = _evaluate(records, alignment_study_ids={"CXR201_IM-77"})
        assert ok.summary["provenance"]["alignment_study_count"] == 1


def test_self_retrieval_guard_bypassing_adapter() -> None:
    # canonicalize_rows alone does not know the evaluator's rules: a test
    # study sharing a train report_uid must refuse at evaluation time.
    adapter = IUxrayAdapter()

    def row(sid, split):
        return {"id": sid, "split": split, "report_uid": sid.split("_")[0],
                "image_count": 2, "image_ref": f"{sid}/0.png",
                "report": f"Report {sid}.", "images": f"{sid}/0.png\n{sid}/1.png"}

    rows = [row("CXR101_IM-1", "train"), row("CXR101_IM-9", "test"),
            row("CXR102_IM-2", "train"), row("CXR301_IM-1", "test"),
            row("CXR201_IM-1", "validation")]
    records = canonicalize_rows(IU_XRAY, rows, adapter.annotation_columns())
    text, image = _vectors()
    _raises(IuPairedError, lambda: _evaluate(records), match="LEAKAGE")


def test_omitted_validation_records_refuse() -> None:
    # F9: direct evaluator calls must supply validation records; without
    # them the exclusion guard cannot be derived, so evaluation refuses.
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        records = _records(Path(tmp) / "ds")
        no_val = [r for r in records if r.split != "validation"]
        _raises(IuPairedError, lambda: _evaluate(no_val),
                match="validation records are mandatory")


def test_validation_uid_leakage_refuses() -> None:
    # A validation study sharing a report_uid with the train corpus must
    # refuse as leakage (records built bypassing the adapter's own guard).
    adapter = IUxrayAdapter()

    def row(sid, split):
        return {"id": sid, "split": split, "report_uid": sid.split("_")[0],
                "image_count": 2, "image_ref": f"{sid}/0.png",
                "report": f"Report {sid}.", "images": f"{sid}/0.png\n{sid}/1.png"}

    rows = [row("CXR101_IM-1", "train"), row("CXR101_IM-9", "validation"),
            row("CXR102_IM-2", "train"), row("CXR301_IM-1", "test"),
            row("CXR201_IM-1", "validation")]
    records = canonicalize_rows(IU_XRAY, rows, adapter.annotation_columns())
    _raises(IuPairedError, lambda: _evaluate(records), match="LEAKAGE")


def test_duplicate_record_id_refuses() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        records = _records(Path(tmp) / "ds")
        doubled = list(records) + [records[0]]
        _raises(IuPairedError, lambda: _evaluate(doubled), match="duplicate record id")


def test_unknown_split_and_blank_encoder_refuse() -> None:
    weird = CanonicalRecord(
        dataset_id="iu-xray", record_id="CXR999_IM-1", split="limbo",
        image_ref="CXR999_IM-1/0.png",
        metadata_values=(MetadataValue(field="report_uid", value="CXR999", raw="CXR999"),),
        text_values=(("report", "x"), ("images", "CXR999_IM-1/0.png")),
    )
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        records = _records(Path(tmp) / "ds") + [weird]
        _raises(IuPairedError, lambda: _evaluate(records), match="unexpected split")
        records = _records(Path(tmp) / "ds2")
        t, i = _vectors()
        _raises(IuPairedError,
                lambda: evaluate_iu_paired(records, text_vectors=t, image_vectors=i,
                                            encoder_id="  "),
                match="encoder_id")


# --------------------------------------------------------------------------- #
# Vector discipline
# --------------------------------------------------------------------------- #
def test_invalid_and_extra_vectors_refuse() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        records = _records(Path(tmp) / "ds")
        t, i = _vectors()

        zero = dict(t, **{"CXR101_IM-1": [0.0, 0.0]})
        _raises(IuPairedError, lambda: _evaluate(records, text=zero), match="zero-norm")

        inf = dict(t, **{"CXR101_IM-1": [float("inf"), 0.0]})
        _raises(IuPairedError, lambda: _evaluate(records, text=inf), match="non-finite")

        wrong_dim = dict(t, **{"CXR101_IM-1": [1.0, 0.0, 0.0]})
        _raises(IuPairedError, lambda: _evaluate(records, text=wrong_dim), match="dim")

        extra_text = dict(t, **{"CXR201_IM-1": [1.0, 0.0]})   # a validation study id
        _raises(IuPairedError, lambda: _evaluate(records, text=extra_text),
                match="not train-corpus")

        extra_image = dict(i, **{"CXR201_IM-1/0.png": [1.0, 0.0]})
        _raises(IuPairedError, lambda: _evaluate(records, image=extra_image),
                match="belong to no test study")


def test_no_twin_anywhere_refuses_metrics() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        root = Path(tmp) / "ds"
        _tree(root)
        _write_json(root / _TEST_REPORT_REL, [
            {"id": f"CXR30{n}_IM-{n}", "image_path": [f"CXR30{n}_IM-{n}/0.png"],
             "report": f"Completely unique {n}.", "split": "test"}
            for n in (1, 2, 3)
        ])
        records = IUxrayAdapter().load_canonical_records(root)
        text = {"CXR101_IM-1": [1.0, 0.0], "CXR102_IM-2": [0.0, 1.0]}
        image = {f"CXR30{n}_IM-{n}/0.png": [1.0, 0.0] for n in (1, 2, 3)}
        _raises(IuPairedError, lambda: _evaluate(records, text=text, image=image),
                match="verbatim-text twin")


def test_evaluator_never_needs_vqa_files() -> None:
    # Behavioural proof VQA cannot influence/tune this evaluation: the VQA
    # and alignment files are absent, records load, evaluation completes.
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        root = Path(tmp) / "ds"
        records = _records(root)
        (root / "test/vqa/iuxray_test.jsonl").unlink()
        result = _evaluate(records)
        assert result.summary["modes"]["first"]["recall_at_1"] == 1.0


# --------------------------------------------------------------------------- #
# Provenance, determinism, artifacts
# --------------------------------------------------------------------------- #
def test_provenance_fields_and_hashes() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        records = _records(Path(tmp) / "ds")
        result = _evaluate(records, alignment_study_ids={"CXR201_IM-1"})
        prov = result.summary["provenance"]
        assert prov["encoder_id"] == "synthetic-test-encoder v0"
        assert prov["code_revision"] == "test-rev-000"
        assert prov["tie_break"] == "score_desc,study_id_asc"
        assert prov["similarity"] == "cosine"
        assert prov["alignment_study_count"] == 1
        assert "NOT gold-report retrieval" in prov["relevance_definition"]

        def sha(payload):
            import hashlib as _h
            blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            return _h.sha256(blob).hexdigest()

        assert prov["corpus_study_ids_sha256"] == sha(["CXR101_IM-1", "CXR102_IM-2"])
        assert prov["query_study_ids_sha256"] == sha(
            ["CXR301_IM-1", "CXR302_IM-2", "CXR303_IM-3"])
        assert prov["validation_study_ids_sha256"] == sha(["CXR201_IM-1", "CXR202_IM-2"])
        for key in ("text_vectors_sha256", "image_vectors_sha256", "records_sha256"):
            assert len(prov[key]) == 64


def test_deterministic_rerun_and_artifact_discipline() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        base = Path(tmp)
        records = _records(base / "ds")
        first = _evaluate(records)
        second = _evaluate(records)
        assert first.summary == second.summary
        assert first.per_query == second.per_query

        out1, out2 = base / "out1", base / "out2"
        hashes1 = write_iu_paired_artifacts(first, out1)
        hashes2 = write_iu_paired_artifacts(second, out2)
        assert hashes1["summary_sha256"] == hashes2["summary_sha256"]
        assert hashes1["per_query_sha256"] == hashes2["per_query_sha256"]
        assert (out1 / "iu_paired_summary.json").read_bytes() == \
            (out2 / "iu_paired_summary.json").read_bytes()

        lines = (out1 / "iu_paired_per_query.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == len(first.per_query) == 9   # 3 queries x 3 modes
        json.loads(lines[0])                              # valid JSONL

        _raises(IuPairedError, lambda: write_iu_paired_artifacts(first, out1),
                match="refusing to overwrite")
        forced = write_iu_paired_artifacts(first, out1, force=True)
        assert forced["summary_sha256"] == hashes1["summary_sha256"]


# --------------------------------------------------------------------------- #
# Synthetic end-to-end: PNG files -> provider -> fake encoder -> evaluator
# --------------------------------------------------------------------------- #
def test_synthetic_png_end_to_end_retrieval() -> None:
    if not _HAS_PIL:
        return
    from PIL import Image

    from app.png_image import read_png_rgb
    from m1.dataset import build_adapter

    with tempfile.TemporaryDirectory(prefix="iu-e2e-") as tmp:
        base = Path(tmp)
        root = base / "ds"
        records = _records(root)
        # Real (tiny, generated) PNGs for every test ref.
        colors = {
            "CXR301_IM-1/0.png": (255, 0, 0), "CXR301_IM-1/1.png": (200, 10, 10),
            "CXR302_IM-2/0.png": (0, 255, 0), "CXR302_IM-2/1.png": (0, 200, 0),
            "CXR303_IM-3/0.png": (0, 0, 255), "CXR303_IM-3/1.png": (10, 10, 200),
        }
        for ref, color in colors.items():
            target = root / ref
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 4), color).save(target)

        def fake_encoder(ref: str):
            """Deterministic stand-in encoder: channel means of decoded RGB."""
            decoded = read_png_rgb(root / ref)
            data = decoded.data
            n = decoded.width * decoded.height
            return [sum(data[0::3]) / n, sum(data[1::3]) / n, sum(data[2::3]) / n]

        adapter = build_adapter("iu-xray", file_decoder=read_png_rgb)
        provider = adapter.image_provider(root)
        image_vectors = {}
        for ref in colors:
            decoded = provider.load(ref)          # through the real provider path
            assert decoded.shape == (4, 4, 3)
            image_vectors[ref] = fake_encoder(ref)
        text_vectors = {"CXR101_IM-1": [1.0, 0.0, 0.0], "CXR102_IM-2": [0.0, 0.0, 1.0]}
        result = evaluate_iu_paired(
            records, text_vectors=text_vectors, image_vectors=image_vectors,
            encoder_id="synthetic-fake-encoder (channel means)", modes=("first",),
            code_revision="test-rev-000",
        )
        # CXR301 (red, twin of CXR101): rank 1. CXR303 (blue, twin of CXR102): rank 1.
        assert result.summary["modes"]["first"]["recall_at_1"] == 1.0
        assert result.summary["modes"]["first"]["n_scored_with_twin"] == 2


# --------------------------------------------------------------------------- #
# Hardening (F3/F4/F6): digest binding, extreme values, dirty-tree revision
# --------------------------------------------------------------------------- #
def test_records_hash_binds_report_text_and_refs() -> None:
    from dataclasses import replace as dc_replace

    def mutated(records, record_id, *, report=None, images=None):
        out = []
        for record in records:
            if record.record_id == record_id:
                texts = tuple(
                    (name,
                     report if name == "report" and report is not None else
                     images if name == "images" and images is not None else value)
                    for name, value in record.text_values
                )
                record = dc_replace(record, text_values=texts)
            out.append(record)
        return out

    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        records = _records(Path(tmp) / "ds")
        base = _evaluate(records).summary["provenance"]["records_sha256"]
        # Changing a validation report's text must change the digest (texts
        # define twin relevance and are now bound into the hash).
        text_mut = mutated(records, "CXR201_IM-1", report="Changed validation text.")
        assert _evaluate(text_mut).summary["provenance"]["records_sha256"] != base
        # Changing a train study's image refs must change the digest too.
        ref_mut = mutated(records, "CXR101_IM-1",
                          images="CXR101_IM-1/9.png\nCXR101_IM-1/8.png")
        assert _evaluate(ref_mut).summary["provenance"]["records_sha256"] != base
        # Identical inputs still hash identically (determinism preserved).
        assert _evaluate(records).summary["provenance"]["records_sha256"] == base


def test_extreme_finite_vectors_normalize_stably() -> None:
    with tempfile.TemporaryDirectory(prefix="iu-paired-") as tmp:
        records = _records(Path(tmp) / "ds")
        text = {"CXR101_IM-1": [1e308, 1e308], "CXR102_IM-2": [1e-300, 1.0]}
        image = {
            "CXR301_IM-1/0.png": [1e308, 0.0],     # overflows naive sum-of-squares
            "CXR301_IM-1/1.png": [1.0, 0.0],
            "CXR302_IM-2/0.png": [5e-324, 0.0],    # smallest subnormal: direction only
            "CXR302_IM-2/1.png": [1.0, 1.0],
            "CXR303_IM-3/0.png": [0.0, 1e308],
            "CXR303_IM-3/1.png": [0.0, 1.0],
        }
        result = _evaluate(records, text=text, image=image, modes=("first",))
        first = result.summary["modes"]["first"]
        assert first["recall_at_1"] == 1.0 and first["n_scored_with_twin"] == 2
        for row in result.per_query:
            for _sid, score in row["ranking"]:
                assert math.isfinite(score)


def test_code_revision_marks_dirty_tree() -> None:
    import shutil
    import subprocess

    if shutil.which("git") is None:
        return
    from m1.experiment.iu_paired import _code_revision

    with tempfile.TemporaryDirectory(prefix="iu-git-") as tmp:
        repo = Path(tmp)

        def git(*args):
            subprocess.run(["git", *args], cwd=repo, check=True,
                           capture_output=True, text=True)

        git("init", "-q")
        git("config", "user.email", "test@example.invalid")
        git("config", "user.name", "hardening-test")
        (repo / "f.txt").write_text("one\n", encoding="utf-8")
        git("add", "f.txt")
        git("commit", "-q", "-m", "one")
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        assert _code_revision(None, repo_root=repo) == head          # clean tree
        (repo / "f.txt").write_text("two\n", encoding="utf-8")       # uncommitted change
        assert _code_revision(None, repo_root=repo) == head + "-dirty"
        assert _code_revision("explicit-rev", repo_root=repo) == "explicit-rev"
