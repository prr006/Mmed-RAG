"""G-RETR — the production workflow CLI (``tools/m1_s4.py``).

End-to-end on fixtures: preflight → verify → plan → rank (status/smoke/authorize)
→ score → record → verify-results, plus the P2 label-scored path and the label
extractor. Every refusal the workflow promises is exercised: tampered manifest,
non-production plan, unauthorised full pass, missing rankings, broken digests.

Nothing here touches a real payload; the payloads are tiny ``.npy`` fixtures
written by :mod:`m1.tests.s4_fixtures`.
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path

from m1 import config
from m1.experiment import s4_driver as drv
from m1.retrieval import rank_run as rr
from m1.tests import s4_fixtures as fx
from tools import m1_s4 as cli

GATE = "G-RETR"


def _write_records(tmp: Path, rows: list[dict]) -> tuple[Path, str]:
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / "records.json"
    body = (json.dumps(rows, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(body)
    import hashlib

    return path, hashlib.sha256(body).hexdigest()


def _mini_p1(tmp: Path, *, n: int = 16, chunk: int = 8) -> dict:
    """A complete mini P1 bundle: records, payloads, plan, manifest, report."""
    rows = fx.records_rows(n, 0, 0)
    recs = fx.parse_records(rows)
    records_path, records_sha = _write_records(tmp, rows)

    image_rows = fx.unit_rows(n, config.EMBED_DIM)
    image_path = tmp / "image_embeddings.npy"
    fx.write_npy(image_path, image_rows)
    import hashlib

    image_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()

    text_rows = fx.unit_rows(n, config.EMBED_DIM, phase=0.61)
    text_path = tmp / "text_embeddings.npy"
    fx.write_npy(text_path, text_rows)
    text_sha = hashlib.sha256(text_path.read_bytes()).hexdigest()

    # prepare's rule at miniature scale: base = image count = records count = n
    corpus = tuple(range(n, 2 * n))
    queries = tuple(range(n))
    plan = rr.RankingPlan(
        track="P1",
        corpus_ids=corpus,
        query_ids=queries,
        corpus_artifact_sha256=text_sha,
        corpus_fingerprint=rr.plan_fingerprint(corpus),
        query_fingerprint=rr.plan_fingerprint(queries),
        config_digest=drv.config_digest(),
        k_store=rr.K_STORE,
        chunk_queries=chunk,
    )
    prepare = tmp / "prepare"
    prepare.mkdir(parents=True, exist_ok=True)
    plan_doc = {"plan": plan.to_dict(), "plan_digest": plan.digest, "pairs": n}
    (prepare / "p1_plan.json").write_bytes(
        (json.dumps(plan_doc, sort_keys=True) + "\n").encode("utf-8")
    )
    pair_rows = [
        {
            "filename": recs.entries[i].filename,
            "query_id": i,
            "image_row": i,
            "corpus_id": n + i,
            "text_row": i,
        }
        for i in range(n)
    ]
    pairs_body = ("\n".join(json.dumps(r, sort_keys=True) for r in pair_rows) + "\n").encode("utf-8")
    (prepare / "p1_pairs.jsonl").write_bytes(pairs_body)
    pairs_sha = hashlib.sha256(pairs_body).hexdigest()
    report = {
        "outputs": {"pairs_sha256": pairs_sha},
        "plan": {"digest": plan.digest},
        "counts": {"image_rows": n, "text_rows": n},
    }
    (prepare / "p1_prepare_report.json").write_bytes(
        (json.dumps(report, sort_keys=True) + "\n").encode("utf-8")
    )
    annotations = tmp / "annotations.csv"
    lines = ["filename,use"] + [f"{r['filename']},Training" for r in rows]
    annotations.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return {
        "prepare": prepare,
        "records": records_path,
        "records_sha": records_sha,
        "image": image_path,
        "image_sha": image_sha,
        "text": text_path,
        "text_sha": text_sha,
        "plan": plan,
        "annotations": annotations,
        "n": n,
    }


def _production_plan_dir(tmp: Path) -> dict:
    """Production-shape P1 plan (7,000 / 7,000) with reconstructible authorities."""
    rows = fx.records_rows(config.TEXT_COUNT, 1_000, 2_000)
    records_path, records_sha = _write_records(tmp / "prod", rows)
    annotations = tmp / "prod" / "annotations.csv"
    lines = ["filename,use"] + [
        f"{r['filename']},Training" for r in rows if r["split"] == config.TRAIN
    ]
    annotations.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    corpus = tuple(range(10_000, 10_000 + config.TEXT_COUNT))
    queries = tuple(range(config.TEXT_COUNT))
    plan = rr.RankingPlan(
        track="P1",
        corpus_ids=corpus,
        query_ids=queries,
        corpus_artifact_sha256="1" * 64,
        corpus_fingerprint=rr.plan_fingerprint(corpus),
        query_fingerprint=rr.plan_fingerprint(queries),
        config_digest=drv.config_digest(),
        k_store=rr.K_STORE,
        chunk_queries=config.CHUNK_ROWS,
    )
    prepare = tmp / "prod_prepare"
    prepare.mkdir(parents=True, exist_ok=True)
    (prepare / "p1_plan.json").write_bytes(
        (json.dumps({"plan": plan.to_dict(), "plan_digest": plan.digest}, sort_keys=True) + "\n").encode("utf-8")
    )
    return {
        "prepare": prepare,
        "plan": plan,
        "records": records_path,
        "records_sha": records_sha,
        "annotations": annotations,
    }


def _rank_to_completion(bundle: dict, run_dir: Path, *, backend: str = "stdlib") -> int:
    return cli.main(
        [
            "rank",
            "--track", "P1",
            "--prepare", str(bundle["prepare"]),
            "--run-dir", str(run_dir),
            "--records", str(bundle["records"]),
            "--records-sha256", bundle["records_sha"],
            "--annotations", str(bundle["annotations"]),
            "--image-emb", str(bundle["image"]),
            "--image-sha256", bundle["image_sha"],
            "--text-emb", str(bundle["text"]),
            "--backend", backend,
            "--max-shards", "2",
        ]
    )


def test_preflight_reports_readiness() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bundle = _mini_p1(Path(tmp))
        code = cli.main(
            [
                "preflight",
                "--prepare", str(bundle["prepare"]),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
                "--image-emb", str(bundle["image"]),
                "--image-sha256", bundle["image_sha"],
                "--text-emb", str(bundle["text"]),
                "--text-sha256", bundle["text_sha"],
                "--run-dir", str(Path(tmp) / "run"),
            ]
        )
        assert code == 0, "a complete mini bundle must pass preflight"


def test_verify_accepts_clean_and_refuses_tampering() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bundle = _mini_p1(Path(tmp))
        code = cli.main(
            [
                "verify",
                "--prepare", str(bundle["prepare"]),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
                "--text-emb", str(bundle["text"]),
            ]
        )
        assert code == 0, "the clean manifest must verify"

        # tamper one manifest row: the recorded pairs digest no longer matches
        pairs = bundle["prepare"] / "p1_pairs.jsonl"
        raw = pairs.read_bytes().decode("utf-8").splitlines()
        row = json.loads(raw[0])
        row["corpus_id"] = 10_099
        raw[0] = json.dumps(row, sort_keys=True)
        pairs.write_bytes(("\n".join(raw) + "\n").encode("utf-8"))
        code = cli.main(
            [
                "verify",
                "--prepare", str(bundle["prepare"]),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
            ]
        )
        assert code == 2, "a modified manifest must be refused"


def test_plan_refuses_non_production_shape_and_accepts_production() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bundle = _mini_p1(Path(tmp))
        code = cli.main(
            [
                "plan", "--track", "P1",
                "--prepare", str(bundle["prepare"]),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
            ]
        )
        assert code == 2, "a 16-query plan is not the production shape"
        prod = _production_plan_dir(Path(tmp))
        code = cli.main(
            [
                "plan", "--track", "P1",
                "--prepare", str(prod["prepare"]),
                "--records", str(prod["records"]),
                "--records-sha256", prod["records_sha"],
                "--annotations", str(prod["annotations"]),
            ]
        )
        assert code == 0, "the production-shape plan must validate"


def test_rank_status_smoke_and_authorization_gate() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bundle = _mini_p1(Path(tmp))
        run_dir = Path(tmp) / "run"

        # status on an empty run
        code = cli.main(
            [
                "rank", "--track", "P1",
                "--prepare", str(bundle["prepare"]),
                "--run-dir", str(run_dir),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
                "--status",
            ]
        )
        assert code == 0

        # full pass without the authorization phrase → refused
        code = cli.main(
            [
                "rank", "--track", "P1",
                "--prepare", str(bundle["prepare"]),
                "--run-dir", str(run_dir),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
                "--image-emb", str(bundle["image"]),
                "--image-sha256", bundle["image_sha"],
                "--text-emb", str(bundle["text"]),
            ]
        )
        assert code == 2, "an unauthorised full pass must be refused"

        # bounded smoke run (max-shards 1 of 2) → partial, exit 2, no phrase needed
        code = cli.main(
            [
                "rank", "--track", "P1",
                "--prepare", str(bundle["prepare"]),
                "--run-dir", str(run_dir),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
                "--image-emb", str(bundle["image"]),
                "--image-sha256", bundle["image_sha"],
                "--text-emb", str(bundle["text"]),
                "--max-shards", "1",
            ]
        )
        assert code == 2, "a partial smoke run reports PARTIAL (exit 2)"

        # resume with the remaining shard → complete
        assert _rank_to_completion(bundle, run_dir) == 0
        assert (run_dir / rr.RANKINGS_JSONL).is_file()

        # status now reports complete
        code = cli.main(
            [
                "rank", "--track", "P1",
                "--prepare", str(bundle["prepare"]),
                "--run-dir", str(run_dir),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
                "--status",
            ]
        )
        assert code == 0

        # the authorised full pass on a fresh directory also works
        fresh = Path(tmp) / "run2"
        code = cli.main(
            [
                "rank", "--track", "P1",
                "--prepare", str(bundle["prepare"]),
                "--run-dir", str(fresh),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
                "--image-emb", str(bundle["image"]),
                "--image-sha256", bundle["image_sha"],
                "--text-emb", str(bundle["text"]),
                "--authorize", cli.AUTHORIZE_PHRASE,
            ]
        )
        assert code == 0, "the explicit phrase must authorise a full pass"


def test_score_p1_end_to_end_writes_summary_and_per_query() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bundle = _mini_p1(Path(tmp))
        run_dir = Path(tmp) / "run"
        assert _rank_to_completion(bundle, run_dir) == 0

        code = cli.main(
            [
                "score", "--track", "P1",
                "--prepare", str(bundle["prepare"]),
                "--run-dir", str(run_dir),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
            ]
        )
        assert code == 0
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert set(summary["endpoints"]) == {"recall@1", "recall@5", "recall@10", "mrr@10"}
        assert summary["n_queries"] == bundle["n"]
        assert summary["pairs"] == bundle["n"]
        per = [
            json.loads(line)
            for line in (run_dir / "per_query.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(per) == bundle["n"]
        assert all(set(row) == {"q", "d", "rank", "recall@1", "recall@5", "recall@10", "mrr@10"} for row in per)

        # scoring without rankings is a refusal, not an empty summary
        empty = Path(tmp) / "empty_run"
        empty.mkdir()
        code = cli.main(
            [
                "score", "--track", "P1",
                "--prepare", str(bundle["prepare"]),
                "--run-dir", str(empty),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
            ]
        )
        assert code == 2


def test_record_then_verify_results_and_tamper_detection() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        prod = _production_plan_dir(Path(tmp))
        run_dir = Path(tmp) / "run"
        run_dir.mkdir()
        (run_dir / "summary.json").write_bytes(
            (json.dumps({"claim_scope": "frozen_alignment"}, sort_keys=True) + "\n").encode()
        )
        (run_dir / "per_query.jsonl").write_bytes(b'{"q": "0", "d": "10000"}\n')

        provenance = {
            "image_emb": fx.payload_ref(10_000),
            "records": {
                "path": "/derived/records.csv",
                "file_sha256": "c" * 64,
                "count": 10_000,
            },
            "checkpoint": {"identifier": "RN50-CC12M", "sha256": "d" * 64, "verified": True},
            "text_emb": fx.payload_ref(
                config.TEXT_COUNT, name="text_embeddings.npy", digest="9" * 64
            ),
            "tokenizer_identifier": "hf-hub:thaottn/OpenCLIP-resnet50-CC12M",
            "tokenizer_context_length": config.TEXT_CONTEXT_LEN,
        }
        prov_path = Path(tmp) / "provenance.json"
        prov_path.write_bytes(json.dumps(provenance).encode())

        code = cli.main(
            [
                "record", "--track", "P1",
                "--prepare", str(prod["prepare"]),
                "--run-dir", str(run_dir),
                "--provenance", str(prov_path),
                "--claim-scope", "frozen_alignment",
                "--arm", "A",
                "--code-sha", "a" * 40,
            ]
        )
        assert code == 0, "a production-shaped record must build"
        ledger = run_dir / "records.jsonl"
        assert ledger.is_file()

        code = cli.main(["verify-results", "--run-dir", str(run_dir)])
        assert code == 0, "recorded digests must match the files"

        # tamper the summary → verify-results refuses
        (run_dir / "summary.json").write_bytes(b'{"claim_scope": "frozen_alignment"}')
        code = cli.main(["verify-results", "--run-dir", str(run_dir)])
        assert code == 2, "a modified output must be caught"


def test_bench_synthetic_reports_parity() -> None:
    code = cli.main(
        [
            "bench", "--synthetic",
            "--corpus", "64", "--queries", "12", "--dim", "32",
            "--chunk-rows", "8",
        ]
    )
    assert code == 0, "the synthetic benchmark must run and pass parity"

    # real mode without digests is a refusal
    code = cli.main(["bench", "--queries", "4"])
    assert code == 2


def test_labels_extraction_from_npz() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = fx.records_rows(2, 1, 1)
        records_path, records_sha = _write_records(root, rows)
        dataset = root / "dataset"
        dataset.mkdir()
        for i, row in enumerate(rows):
            npz_path = dataset / row["filename"]
            with zipfile.ZipFile(npz_path, "w") as zf:
                payload = fx.npy_bytes([[float(i % 2)]])
                zf.writestr("glaucoma.npy", payload)

        out = root / "labels.json"
        code = cli.main(
            [
                "labels",
                "--dataset", str(dataset),
                "--records", str(records_path),
                "--records-sha256", records_sha,
                "--split", "train",
                "--out", str(out),
            ]
        )
        assert code == 0
        labels = json.loads(out.read_text(encoding="utf-8"))
        assert set(labels) == {r["filename"] for r in rows if r["split"] == config.TRAIN}
        assert set(labels.values()) <= {0, 1}

        # a missing npz is a refusal, not a dropped row
        (dataset / rows[0]["filename"]).unlink()
        code = cli.main(
            [
                "labels",
                "--dataset", str(dataset),
                "--records", str(records_path),
                "--records-sha256", records_sha,
                "--split", "train",
                "--out", str(root / "bad.json"),
            ]
        )
        assert code == 2


def test_p2_rank_and_score_label_firewall_order() -> None:
    """P2: rank without labels, then score with labels post-freeze, AUROC out."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = fx.records_rows(16, 0, 8)  # 16 train (corpus >= k_store), 8 test (queries)
        records_path, records_sha = _write_records(root, rows)
        image_path = root / "image_embeddings.npy"
        fx.write_npy(image_path, fx.unit_rows(24, config.EMBED_DIM))
        import hashlib

        image_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()

        run_dir = root / "run"
        # rank: no label argument exists on this command at all
        code = cli.main(
            [
                "rank", "--track", "P2",
                "--run-dir", str(run_dir),
                "--records", str(records_path),
                "--records-sha256", records_sha,
                "--image-emb", str(image_path),
                "--image-sha256", image_sha,
                "--max-shards", "1",
                "--lenient",
            ]
        )
        assert code == 0, "the bounded P2 smoke pass must complete"

        corpus_labels = {
            r["filename"]: i % 2 for i, r in enumerate(rows) if r["split"] == config.TRAIN
        }
        test_labels = {
            r["filename"]: (i + 1) % 2 for i, r in enumerate(rows) if r["split"] == config.TEST
        }
        corpus_path = root / "corpus_labels.json"
        test_path = root / "test_labels.json"
        corpus_path.write_bytes(json.dumps(corpus_labels).encode())
        test_path.write_bytes(json.dumps(test_labels).encode())

        # before the labels exist, score refuses — nothing is guessed
        code = cli.main(
            [
                "score", "--track", "P2",
                "--run-dir", str(run_dir),
                "--records", str(records_path),
                "--records-sha256", records_sha,
                "--lenient",
            ]
        )
        assert code == 2, "P2 scoring without label files must refuse"

        code = cli.main(
            [
                "score", "--track", "P2",
                "--run-dir", str(run_dir),
                "--records", str(records_path),
                "--records-sha256", records_sha,
                "--image-sha256", image_sha,
                "--corpus-labels", str(corpus_path),
                "--test-labels", str(test_path),
                "--lenient",
            ]
        )
        assert code == 0, "post-freeze label scoring must succeed"
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["claim_scope"] == "knn_confirmatory"
        assert 0.0 <= summary["auroc"] <= 1.0
        assert len(summary["frozen_ranking_digest"]) == 64
        per = (run_dir / "per_query.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(per) == 8, "one frozen fraction per test query"

        # a label file naming an unknown filename is a refusal
        bad = root / "bad_labels.json"
        bad.write_bytes(json.dumps({"ghost.npz": 1}).encode())
        code = cli.main(
            [
                "score", "--track", "P2",
                "--run-dir", str(run_dir),
                "--records", str(records_path),
                "--records-sha256", records_sha,
                "--image-sha256", image_sha,
                "--corpus-labels", str(bad),
                "--test-labels", str(test_path),
                "--lenient",
            ]
        )
        assert code == 2, "a label for an unknown filename must be refused"


def test_rank_rejects_wrong_digest_and_missing_files() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bundle = _mini_p1(Path(tmp))
        run_dir = Path(tmp) / "run"
        code = cli.main(
            [
                "rank", "--track", "P1",
                "--prepare", str(bundle["prepare"]),
                "--run-dir", str(run_dir),
                "--records", str(bundle["records"]),
                "--records-sha256", "b" * 64,  # wrong expected digest
                "--annotations", str(bundle["annotations"]),
                "--image-emb", str(bundle["image"]),
                "--image-sha256", bundle["image_sha"],
                "--text-emb", str(bundle["text"]),
                "--max-shards", "1",
            ]
        )
        assert code == 2, "a records digest mismatch must refuse"

        code = cli.main(
            [
                "rank", "--track", "P1",
                "--prepare", str(bundle["prepare"]),
                "--run-dir", str(run_dir),
                "--records", str(bundle["records"]),
                "--records-sha256", bundle["records_sha"],
                "--annotations", str(bundle["annotations"]),
                "--image-emb", str(bundle["image"]),
                "--image-sha256", "e" * 64,  # wrong payload digest
                "--text-emb", str(bundle["text"]),
                "--max-shards", "1",
            ]
        )
        assert code == 2, "a payload digest mismatch must refuse"
