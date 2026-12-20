#!/usr/bin/env python3
"""m1_s4 — the production workflow CLI: preflight → … → report, one door at a time.

Every stage of the S4 retrieval workflow is a subcommand here, so an operator
never assembles Python by hand. Each subcommand prints one JSON block (the
evidence for that stage) and exits 0 on success, 2 on a refusal. Refusals name
the invariant; nothing is repaired, clamped or defaulted into success.

    python tools/m1_s4.py preflight  --prepare runs/prepare/p1 --records …
    python tools/m1_s4.py verify     --prepare runs/prepare/p1 [--records … --annotations …]
    python tools/m1_s4.py plan       --track P1 --prepare runs/prepare/p1
    python tools/m1_s4.py bench      --synthetic [--corpus 2000 --queries 100]
    python tools/m1_s4.py rank       --track P1 --prepare … --run-dir … --image-emb … --image-sha256 …
    python tools/m1_s4.py score      --track P1 --prepare … --run-dir …
    python tools/m1_s4.py record     --run-dir … --provenance … --arm A
    python tools/m1_s4.py report     --run-dir … --provenance … --verification "…" 
    python tools/m1_s4.py verify-results --run-dir …

Authorization (mission rule): a *full* pass over real payloads requires
``--authorize "I UNDERSTAND THIS RANKS THE FULL EXPERIMENT"``. Bounded smoke runs
(``--max-shards N``) and ``--status`` never need it, so the cheap checks stay
cheap. Nothing in this CLI reads a label before the rankings it scores are
already frozen on disk — the P2 label files are opened only inside ``score``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m1 import config  # noqa: E402
from m1.data.schema import M1Error  # noqa: E402
from m1.embedding.alignment import parse_records  # noqa: E402
from m1.embedding.artifacts import (  # noqa: E402
    ArtifactError,
    ArtifactSpec,
    inspect as inspect_artifact,
    row_values,
    sha256_file,
)
from m1.eval.retrieval import Pair  # noqa: E402
from m1.experiment import s4_driver as drv  # noqa: E402
from m1.experiment.p1_manifest import (  # noqa: E402
    P1ManifestError,
    load_p1_pairs,
    reconstruct_p1_plan,
)
from m1.experiment.p2_plan import build_p2_plan, plan_report  # noqa: E402
from m1.retrieval.rank_run import (  # noqa: E402
    RANKINGS_JSONL,
    RankingPlan,
    load_rankings,
)

AUTHORIZE_PHRASE = "I UNDERSTAND THIS RANKS THE FULL EXPERIMENT"
PLAN_JSON = "p1_plan.json"
PREPARE_REPORT_JSON = "p1_prepare_report.json"
PAIRS_JSONL = "p1_pairs.jsonl"
SUMMARY_JSON = "summary.json"
PER_QUERY_JSONL = "per_query.jsonl"
RECORDS_JSONL = "records.jsonl"


class CliError(M1Error):
    """A stage refused to run; the message names the invariant."""


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _emit(payload: Mapping[str, object], *, code: int = 0) -> int:
    print(json.dumps(dict(payload), indent=2, sort_keys=True, default=str))
    return code


def _die(message: str) -> int:
    print(f"REFUSED: {message}", file=sys.stderr)
    return 2


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise CliError(f"missing file: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CliError(f"{path.name}: invalid JSON — {exc}") from None
    if not isinstance(doc, dict):
        raise CliError(f"{path.name}: expected a JSON object")
    return doc


def read_plan_file(path: str | Path) -> dict:
    """Read a prepared plan file; the recorded digest is checked on reconstruction."""
    target = Path(path)
    doc = _load_json(target)
    if "plan" not in doc or "plan_digest" not in doc:
        raise CliError(f"{target.name}: no plan block (not a prepare output?)")
    return doc


def load_p1_plan(prepare: Path, args) -> tuple[RankingPlan, dict]:
    """Rebuild the P1 plan's id lists from records + annotations, digest-checked.

    The plan file carries scalars and fingerprints only; the ids come from their
    authorities (records rows, CSV training order). ``reconstruct_p1_plan`` then
    proves the rebuilt plan hashes to the frozen digest — so a plan file paired
    with the wrong records/CSV is refused rather than silently reinterpreted.
    """
    doc = read_plan_file(prepare / PLAN_JSON)
    if not getattr(args, "records", None) or not getattr(args, "annotations", None):
        raise CliError(
            "the P1 plan stores no id lists — pass --records and --annotations so "
            "they can be re-derived and digest-checked"
        )
    recs, _ = load_records(args.records, expected_sha256=args.records_sha256)
    tool = _prepare_tool()
    order = tool.training_order(tool.read_annotation_rows(Path(args.annotations)))
    base = None
    report_path = prepare / PREPARE_REPORT_JSON
    if report_path.is_file():
        report = _load_json(report_path)
        base = (report.get("namespaces") or {}).get("corpus_id_base")
    try:
        plan = reconstruct_p1_plan(
            records=recs,
            text_order=order,
            plan_doc=doc["plan"],
            recorded_digest=str(doc["plan_digest"]),
            corpus_id_base=int(base) if base is not None else None,
        )
    except P1ManifestError as exc:
        raise CliError(str(exc)) from None
    return plan, doc





def _prepare_tool():
    """Import tools/s4_prepare_p1.py for its approved digests and CSV authority."""
    import importlib.util

    source = ROOT / "tools" / "s4_prepare_p1.py"
    spec = importlib.util.spec_from_file_location("m1_s4_prepare_tool", source)
    if spec is None or spec.loader is None:
        raise CliError(f"cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


def load_records(path: str | Path, *, expected_sha256: str | None = None) -> tuple[object, str]:
    """Parse the records file; verify its digest against the expected value.

    The default expectation is the §8.2 approved digest baked into the prepare
    tool; tests and non-approved corpora pass an explicit ``--records-sha256``
    (an expected value, not an override of one).
    """
    target = Path(path)
    if not target.is_file():
        raise CliError(f"missing records file: {target}")
    actual = sha256_file(target)
    expected = expected_sha256 or _prepare_tool().APPROVED_RECORDS_SHA256
    if actual.lower() != expected.lower():
        raise CliError(
            f"records digest {actual[:12]}… != expected {expected[:12]}… (K15: no override)"
        )
    try:
        rows = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CliError(f"{target.name}: invalid JSON — {exc}") from None
    if not isinstance(rows, list):
        raise CliError(f"{target.name}: expected a JSON list of records")
    return parse_records(rows), actual


def load_rows(spec: ArtifactSpec, row_ids: Sequence[int]) -> dict[int, list[float]]:
    """Read the wanted rows of a validated payload (numpy when present, struct else)."""
    info = inspect_artifact(spec)  # K15 digest first, always
    missing = [r for r in row_ids if not 0 <= r < info.count]
    if missing:
        raise CliError(
            f"{spec.path.name}: row(s) {missing[:3]} outside 0..{info.count - 1}"
        )
    try:
        import numpy as np
    except Exception:  # noqa: BLE001 - stdlib fallback below
        np = None
    if np is not None:
        matrix = np.load(spec.path)
        out = {int(r): [float(x) for x in matrix[int(r)]] for r in row_ids}
        return out
    return {int(r): list(row_values(info, int(r))) for r in row_ids}


def _p1_inputs(args) -> tuple[RankingPlan, Path]:
    prepare = Path(args.prepare)
    plan, _doc = load_p1_plan(prepare, args)
    if plan.track != "P1":
        raise CliError(f"plan track is {plan.track!r}; expected P1")
    return plan, prepare


def _write_json(path: Path, payload: Mapping[str, object]) -> tuple[Path, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = (json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    path.write_bytes(body)
    return path, hashlib.sha256(body).hexdigest()


def write_per_query(
    directory: Path, rankings: Mapping[str, Sequence], pairs: Sequence[Pair]
) -> tuple[Path, str]:
    """One row per paired query: the rank and the four endpoint values (D18)."""
    from m1.eval import metrics

    rows = []
    for pair in pairs:
        stored = rankings.get(pair.query)
        rank = None
        if stored is not None:
            target = int(pair.document)
            for position, entry in enumerate(stored, start=1):
                item = int(entry[0]) if isinstance(entry, (tuple, list)) else int(entry)
                if item == target:
                    rank = position
                    break
        rows.append(
            {
                "q": pair.query,
                "d": pair.document,
                "rank": rank,
                "recall@1": metrics.recall_at_k(rank, 1),
                "recall@5": metrics.recall_at_k(rank, 5),
                "recall@10": metrics.recall_at_k(rank, 10),
                "mrr@10": metrics.reciprocal_rank(rank, 10),
            }
        )
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / PER_QUERY_JSONL
    body = ("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n").encode("utf-8")
    target.write_bytes(body)
    return target, hashlib.sha256(body).hexdigest()


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #
def cmd_preflight(args) -> int:
    """Environment + artefact presence/digests before anything expensive runs."""
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str, *, required: bool = True) -> None:
        checks.append({"name": name, "ok": bool(ok), "required": required, "detail": detail})

    check(
        "python",
        sys.version_info >= (3, 11),
        f"{sys.version.split()[0]} (3.11+ required)",
    )
    for module in ("numpy", "torch", "open_clip", "faiss", "pytest"):
        try:
            __import__(module)
            present = True
        except Exception:  # noqa: BLE001 - presence probe only
            present = False
        check(
            f"module:{module}",
            True,
            "importable" if present else "absent",
            required=module in ("numpy",) and bool(getattr(args, "require_numpy", False)),
        )

    prepare = Path(args.prepare) if args.prepare else None
    if prepare is not None:
        for name in (PLAN_JSON, PAIRS_JSONL, PREPARE_REPORT_JSON):
            check(f"prepare:{name}", (prepare / name).is_file(), str(prepare / name))
        if (prepare / PLAN_JSON).is_file():
            try:
                doc = read_plan_file(prepare / PLAN_JSON)
                plan_doc = doc["plan"]
                check(
                    "plan:file",
                    plan_doc.get("track") == "P1",
                    f"track={plan_doc.get('track')} · "
                    f"{plan_doc.get('query_count')} queries · "
                    f"{plan_doc.get('corpus_count')} corpus · digest "
                    f"{str(doc['plan_digest'])[:12]}…",
                )
                if args.records and args.annotations:
                    plan, _ = load_p1_plan(prepare, args)
                    check(
                        "plan:rebuild",
                        True,
                        f"records+annotations reproduce digest {plan.digest[:12]}…",
                    )
                    check(
                        "plan:production-count",
                        len(plan.query_ids) == config.TEXT_COUNT,
                        f"{len(plan.query_ids)} vs TEXT_COUNT={config.TEXT_COUNT}",
                        required=False,  # the `plan` subcommand is the hard gate
                    )
                else:
                    check(
                        "plan:rebuild",
                        True,
                        "skipped (pass --records and --annotations to digest-check ids)",
                        required=False,
                    )
            except (CliError, M1Error) as exc:
                check("plan:load", False, str(exc))

    if args.records:
        try:
            _recs, digest = load_records(
                args.records, expected_sha256=getattr(args, "records_sha256", None)
            )
            check("records:digest", True, digest[:16] + "…")
        except (CliError, M1Error) as exc:
            check("records:digest", False, str(exc))
    if args.image_emb:
        present = Path(args.image_emb).is_file()
        check("image-payload:present", present, str(args.image_emb))
        if present and args.image_sha256:
            actual = sha256_file(args.image_emb)
            check(
                "image-payload:digest",
                actual.lower() == args.image_sha256.lower(),
                f"{actual[:16]}… vs expected {args.image_sha256[:16]}…",
            )
    if args.text_emb:
        present = Path(args.text_emb).is_file()
        check("text-payload:present", present, str(args.text_emb))
        if present and args.text_sha256:
            actual = sha256_file(args.text_emb)
            check(
                "text-payload:digest",
                actual.lower() == args.text_sha256.lower(),
                f"{actual[:16]}… vs expected {args.text_sha256[:16]}…",
            )

    try:
        import shutil

        target = Path(args.run_dir) if args.run_dir else ROOT
        usage = shutil.disk_usage(target if target.exists() else ROOT)
        check(
            "disk:free",
            usage.free > 2 * 1024**3,
            f"{usage.free / 1024**3:.1f} GiB free at {target} (2 GiB floor)",
        )
    except OSError as exc:
        check("disk:free", False, str(exc))

    required_failed = [c for c in checks if c["required"] and not c["ok"]]
    return _emit(
        {
            "stage": "preflight",
            "ok": not required_failed,
            "checks": checks,
            "required_failures": [c["name"] for c in required_failed],
        },
        code=2 if required_failed else 0,
    )


def cmd_verify(args) -> int:
    """Plan digest, pair manifest and payload digests — the artefact gate."""
    plan, doc = _p1_inputs(args)
    evidence: dict[str, object] = {
        "stage": "verify",
        "plan_digest": plan.digest,
        "track": plan.track,
        "queries": len(plan.query_ids),
        "corpus": len(plan.corpus_ids),
    }

    prepare = Path(args.prepare)
    pairs_path = prepare / PAIRS_JSONL
    image_filenames = text_filenames = None
    if args.records:
        recs, records_digest = load_records(
            args.records, expected_sha256=args.records_sha256
        )
        image_filenames = {e.row: e.filename for e in recs.entries}
        evidence["records_digest"] = records_digest
        if args.annotations:
            tool = _prepare_tool()
            csv_rows = tool.read_annotation_rows(Path(args.annotations))
            order = tool.training_order(csv_rows)
            text_filenames = {i: name for i, name in enumerate(order)}
            evidence["annotations"] = str(args.annotations)
            evidence["text_order"] = hashlib.sha256(
                json.dumps({"n": len(order), "order": list(order)},
                           sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
    try:
        pairs = load_p1_pairs(
            pairs_path,
            plan=plan,
            image_filenames=image_filenames,
            text_filenames=text_filenames,
        )
    except P1ManifestError as exc:
        return _die(f"pair manifest: {exc}")
    evidence["pairs"] = len(pairs)
    evidence["pairs_sha256"] = sha256_file(pairs_path)

    report_path = prepare / PREPARE_REPORT_JSON
    if report_path.is_file():
        report = _load_json(report_path)
        recorded = (report.get("outputs") or {}).get("pairs_sha256")
        if recorded:
            match = str(recorded).lower() == evidence["pairs_sha256"]
            evidence["pairs_match_prepare_report"] = match
            if not match:
                return _die(
                    f"p1_pairs.jsonl digest {str(evidence['pairs_sha256'])[:12]}… != "
                    f"prepare report {str(recorded)[:12]}… — the manifest was modified"
                )
        recorded_plan = report.get("plan", {}).get("digest")
        if recorded_plan and str(recorded_plan) != plan.digest:
            return _die(
                f"plan digest {plan.digest[:12]}… != prepare report {recorded_plan[:12]}…"
            )
        evidence["prepare_report_checked"] = True

    if args.text_emb:
        try:
            info = inspect_artifact(
                ArtifactSpec(
                    path=Path(args.text_emb),
                    expected_shape=(len(plan.corpus_ids), config.EMBED_DIM),
                    file_sha256=plan.corpus_artifact_sha256,
                    role="text",
                )
            )
            evidence["text_payload"] = {
                "path": str(args.text_emb),
                "file_sha256": info.file_sha256,
                "shape": [info.count, info.dim],
            }
        except ArtifactError as exc:
            return _die(f"text payload: {exc}")

    return _emit(evidence)


def cmd_plan(args) -> int:
    """Validate a plan against the protocol and print its report."""
    if args.track == "P1":
        if not args.prepare:
            return _die("plan --track P1 needs --prepare")
        plan, _ = _p1_inputs(args)
        problems = []
        if len(plan.query_ids) != config.TEXT_COUNT:
            problems.append(f"{len(plan.query_ids)} queries vs TEXT_COUNT {config.TEXT_COUNT}")
        if len(plan.corpus_ids) != config.TEXT_COUNT:
            problems.append(f"{len(plan.corpus_ids)} corpus vs TEXT_COUNT {config.TEXT_COUNT}")
        if plan.k_store < 15:
            problems.append(f"k_store {plan.k_store} below the stored depth 15")
        base = min(plan.corpus_ids)
        if list(sorted(plan.corpus_ids)) != list(range(base, base + len(plan.corpus_ids))):
            problems.append("corpus ids are not a contiguous block")
        payload = {
            "stage": "plan",
            "track": "P1",
            "plan_digest": plan.digest,
            "queries": len(plan.query_ids),
            "corpus": len(plan.corpus_ids),
            "corpus_id_base": base,
            "k_store": plan.k_store,
            "ok": not problems,
            "problems": problems,
        }
        return _emit(payload, code=2 if problems else 0)

    # P2: build from records (deterministic) and report
    recs, digest = load_records(
        args.records, expected_sha256=args.records_sha256
    ) if args.records else (None, None)
    if recs is None:
        return _die("P2 plan needs --records")
    plan = build_p2_plan(
        records=recs,
        image_artifact_sha256=args.image_sha256 or "0" * 64,
        config_digest=drv.config_digest(),
        strict=not args.lenient,
    )
    return _emit({"stage": "plan", "records_digest": digest, **plan_report(plan, records=recs)})


def cmd_bench(args) -> int:
    """P1-shaped benchmark: image queries × text corpus, stdlib vs numpy rates."""
    from m1.retrieval.numpy_backend import (
        numpy_available,
        parity_problems,
        search_auto,
    )

    if args.synthetic:
        rng = random.Random(args.seed)
        dim = args.dim
        corpus = [
            [rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(args.corpus)
        ]
        queries = [
            [rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(args.queries)
        ]
        ids = list(range(args.corpus))
        source = {
            "kind": "synthetic",
            "corpus": args.corpus,
            "queries": args.queries,
            "dim": dim,
            "seed": args.seed,
        }
    else:
        if not (args.image_emb and args.image_sha256 and args.text_emb and args.text_sha256):
            return _die(
                "real-mode bench needs --image-emb/--image-sha256 and "
                "--text-emb/--text-sha256 (expected digests, K15)"
            )
        try:
            image_info = inspect_artifact(
                ArtifactSpec(
                    path=Path(args.image_emb),
                    expected_shape=(10_000, config.EMBED_DIM),
                    file_sha256=args.image_sha256,
                    role="image",
                )
            )
            text_info = inspect_artifact(
                ArtifactSpec(
                    path=Path(args.text_emb),
                    expected_shape=(config.TEXT_COUNT, config.EMBED_DIM),
                    file_sha256=args.text_sha256,
                    role="text",
                )
            )
        except ArtifactError as exc:
            return _die(f"payload: {exc}")
        rng = random.Random(args.sample_seed)
        query_rows = sorted(rng.sample(range(image_info.count), args.queries))
        text_ids = list(range(text_info.count))
        corpus = load_rows(
            ArtifactSpec(
                path=Path(args.text_emb),
                expected_shape=(config.TEXT_COUNT, config.EMBED_DIM),
                file_sha256=args.text_sha256,
                role="text",
            ),
            text_ids,
        )
        queries = load_rows(
            ArtifactSpec(
                path=Path(args.image_emb),
                expected_shape=(10_000, config.EMBED_DIM),
                file_sha256=args.image_sha256,
                role="image",
            ),
            query_rows,
        )
        ids = text_ids
        corpus = [corpus[i] for i in text_ids]
        queries = [queries[i] for i in query_rows]
        source = {
            "kind": "real-payloads",
            "image": str(args.image_emb),
            "text": str(args.text_emb),
            "queries_sampled": len(query_rows),
            "sample_seed": args.sample_seed,
        }

    results: dict[str, object] = {"stage": "bench", "source": source, "k": args.k}
    rates: dict[str, float] = {}
    outcomes: dict[str, object] = {}
    for backend in ("stdlib", "numpy"):
        if backend == "numpy" and not numpy_available():
            results["numpy"] = "absent — stdlib only on this machine"
            continue
        started = time.perf_counter()
        outcome = search_auto(
            ids, corpus, queries, args.k, backend=backend, chunk_rows=args.chunk_rows
        )
        elapsed = time.perf_counter() - started
        per_query = elapsed / max(1, len(queries))
        rates[backend] = per_query
        outcomes[backend] = outcome
        results[backend] = {
            "seconds_total": round(elapsed, 4),
            "seconds_per_query": round(per_query, 6),
            "boundary_ties": outcome.boundary_ties,
        }

    if "numpy" in outcomes:
        problems = parity_problems(outcomes["stdlib"], outcomes["numpy"])
        results["parity"] = {"ok": not problems, "problems": problems[:10]}
        if problems:
            return _emit(results, code=2)

    if "stdlib" in rates:
        results["projection_full_p1_minutes"] = round(rates["stdlib"] * 7_000 / 60, 1)
        results["projection_full_p2_minutes"] = round(rates["stdlib"] * 2_000 / 60, 1)
        if "numpy" in rates and rates["numpy"] > 0:
            results["speedup_numpy"] = round(rates["stdlib"] / rates["numpy"], 2)
    return _emit(results)


def cmd_rank(args) -> int:
    """Run or resume the sharded ranking pass (or report its status)."""
    if not args.records:
        return _die(f"{args.track} rank needs --records (payload row count + digest, K15)")
    recs, records_digest = load_records(
        args.records, expected_sha256=args.records_sha256
    )
    if args.track == "P1":
        plan, _ = _p1_inputs(args)
    else:
        plan = build_p2_plan(
            records=recs,
            image_artifact_sha256=args.image_sha256 or "0" * 64,
            config_digest=drv.config_digest(),
            strict=not args.lenient,
        )

    run_dir = Path(args.run_dir)
    if args.status:
        from m1.retrieval.rank_run import ChunkedRankRunner

        runner = ChunkedRankRunner(
            run_dir, plan, corpus_vectors={}, query_vectors={}, backend=args.backend
        )
        # status() needs no vectors: shards() reads only meta/content digests
        return _emit({"stage": "status", "records_digest": records_digest, **runner.status()})

    # authorization gate: a full pass over real payloads needs the explicit phrase
    full_pass = args.max_shards is None
    if full_pass and args.authorize != AUTHORIZE_PHRASE:
        return _die(
            "a full ranking pass needs --authorize \"" + AUTHORIZE_PHRASE + "\" "
            "(or bound it with --max-shards N / inspect with --status)"
        )
    if not args.image_emb or not args.image_sha256:
        return _die("rank needs --image-emb and --image-sha256 (expected digest, K15)")

    image_spec = ArtifactSpec(
        path=Path(args.image_emb),
        expected_shape=(recs.count, config.EMBED_DIM),
        file_sha256=args.image_sha256,
        role="image",
    )
    if args.track == "P1":
        if not args.text_emb:
            return _die("P1 rank needs --text-emb (the corpus payload)")
        corpus_spec = ArtifactSpec(
            path=Path(args.text_emb),
            expected_shape=(len(plan.corpus_ids), config.EMBED_DIM),
            file_sha256=plan.corpus_artifact_sha256,
            role="text",
        )
        corpus_ids = list(plan.corpus_ids)
        query_ids = list(plan.query_ids)
    else:
        corpus_spec = image_spec
        corpus_ids = list(plan.corpus_ids)
        query_ids = list(plan.query_ids)

    started = time.perf_counter()
    try:
        if args.track == "P1":
            # text payload rows are corpus_id - base (prepare's namespace rule)
            base = min(plan.corpus_ids)
            text_rows = load_rows(corpus_spec, [cid - base for cid in plan.corpus_ids])
            corpus = {cid: text_rows[cid - base] for cid in plan.corpus_ids}
            queries = load_rows(image_spec, query_ids)
        else:
            corpus = load_rows(corpus_spec, corpus_ids)
            queries = load_rows(image_spec, query_ids)
    except (ArtifactError, CliError) as exc:
        return _die(str(exc))

    driver = drv.S4Driver(plan=plan, directory=run_dir)
    try:
        result = driver.rank(
            corpus_vectors=corpus,
            query_vectors=queries,
            max_shards=args.max_shards,
            backend=args.backend,
        )
    except M1Error as exc:
        return _die(f"rank: {exc}")
    return _emit(
        {
            "stage": "rank",
            "track": args.track,
            "backend": args.backend,
            "wall_clock_s": round(time.perf_counter() - started, 3),
            "run_dir": str(run_dir),
            **result,
        },
        code=0 if result.get("state") == "complete" else 2,
    )


def cmd_score(args) -> int:
    """Score a finalised ranking; P1 reads the manifest, P2 reads labels post-freeze."""
    run_dir = Path(args.run_dir)
    rankings_path = run_dir / RANKINGS_JSONL
    if not rankings_path.is_file():
        return _die(f"missing {rankings_path} — run `rank` first (partial runs are not scoreable)")
    try:
        rankings, meta = load_rankings(rankings_path)
    except (M1Error, OSError) as exc:
        return _die(f"rankings: {exc}")

    if args.track == "P1":
        plan, _ = _p1_inputs(args)
        image_filenames = text_filenames = None
        if args.records:
            recs, _ = load_records(args.records, expected_sha256=args.records_sha256)
            image_filenames = {e.row: e.filename for e in recs.entries}
            if args.annotations:
                tool = _prepare_tool()
                order = tool.training_order(
                    tool.read_annotation_rows(Path(args.annotations))
                )
                text_filenames = {i: name for i, name in enumerate(order)}
        try:
            pairs = load_p1_pairs(
                Path(args.prepare) / PAIRS_JSONL,
                plan=plan,
                image_filenames=image_filenames,
                text_filenames=text_filenames,
            )
        except P1ManifestError as exc:
            return _die(f"pair manifest: {exc}")
        driver = drv.S4Driver(plan=plan, directory=run_dir)
        try:
            summary = driver.score_p1(
                rankings, pairs, expected_pairs=len(plan.query_ids)
            )
        except (drv.DriverError, M1Error) as exc:
            return _die(f"score_p1: {exc}")
        summary_block = {
            "schema": "m1.s4.summary/1",
            "plan_digest": plan.digest,
            "n_queries": summary["n_queries"],
            "pairs": summary["pairs"],
            "k_store": plan.k_store,
            "rankings_backend": meta.get("backend", "stdlib"),
            "rankings_sha256": meta.get("content_sha256"),
            **summary,
        }
        _path, summary_sha = _write_json(run_dir / SUMMARY_JSON, summary_block)
        per_path, per_sha = write_per_query(run_dir, rankings, pairs)
        return _emit(
            {
                "stage": "score",
                "track": "P1",
                "endpoints": summary["endpoints"],
                "rank_distribution": summary["rank_distribution"],
                "summary_json": str(run_dir / SUMMARY_JSON),
                "summary_sha256": summary_sha,
                "per_query_jsonl": str(per_path),
                "per_query_sha256": per_sha,
            }
        )

    # ---- P2: plan from records, labels only now that rankings are on disk ----
    if not args.records:
        return _die("P2 score needs --records")
    if not (args.corpus_labels and args.test_labels):
        return _die("P2 score needs --corpus-labels and --test-labels (filename → 0/1)")
    recs, _ = load_records(args.records, expected_sha256=args.records_sha256)
    plan = build_p2_plan(
        records=recs,
        image_artifact_sha256=args.image_sha256 or "0" * 64,
        config_digest=drv.config_digest(),
        strict=not args.lenient,
    )
    if set(rankings) != {str(int(q)) for q in plan.query_ids}:
        return _die("stored rankings do not match the P2 plan's query set")

    def read_labels(path: Path) -> dict[str, int]:
        doc = _load_json(path)
        out: dict[str, int] = {}
        for name, value in doc.items():
            if name not in recs.filenames():
                raise CliError(f"{path.name}: {name!r} is not a record filename")
            if value not in (0, 1):
                raise CliError(f"{path.name}: {name!r} label {value!r} not in {{0,1}}")
            out[name] = int(value)
        return out

    try:
        corpus_by_name = read_labels(Path(args.corpus_labels))
        test_by_name = read_labels(Path(args.test_labels))
    except (CliError, M1Error) as exc:
        return _die(str(exc))

    corpus_labels = {recs.row_of(name): label for name, label in corpus_by_name.items()}
    # test labels are keyed by query id string — joined by filename via records
    test_labels = {str(recs.row_of(name)): label for name, label in test_by_name.items()}
    driver = drv.S4Driver(plan=plan, directory=run_dir)
    try:
        summary = driver.score_p2(
            rankings,
            corpus_labels=corpus_labels,
            test_labels=test_labels,
            queries=[str(int(q)) for q in plan.query_ids],
        )
    except (drv.DriverError, M1Error) as exc:
        return _die(f"score_p2: {exc}")
    summary_block = {
        "schema": "m1.s4.summary/1",
        "plan_digest": plan.digest,
        "rankings_backend": meta.get("backend", "stdlib"),
        "rankings_sha256": meta.get("content_sha256"),
        **summary,
    }
    _path, summary_sha = _write_json(run_dir / SUMMARY_JSON, summary_block)

    # per-query rows (the frozen fractions) — same outputs contract as P1
    from m1.eval import retrieval_metrics as rmetrics

    fractions = rmetrics.p2_knn_scores(
        drv._ids(rankings), corpus_labels,
        queries=[str(int(q)) for q in plan.query_ids],
        k=config.PRIMARY_K,
    )
    per_rows = [
        {"q": name, "fraction": value}
        for name, value in sorted(fractions.items())
    ]
    per_path = run_dir / PER_QUERY_JSONL
    per_body = ("\n".join(json.dumps(r, sort_keys=True) for r in per_rows) + "\n").encode("utf-8")
    per_path.write_bytes(per_body)
    per_sha = hashlib.sha256(per_body).hexdigest()
    return _emit(
        {
            "stage": "score",
            "track": "P2",
            "auroc": summary["auroc"],
            "n_queries": summary["n_queries"],
            "frozen_ranking_digest": summary["frozen_ranking_digest"],
            "summary_json": str(run_dir / SUMMARY_JSON),
            "summary_sha256": summary_sha,
            "per_query_jsonl": str(per_path),
            "per_query_sha256": per_sha,
        }
    )


def cmd_record(args) -> int:
    """Build the retrieval run record from the run's outputs + provenance block."""
    run_dir = Path(args.run_dir)
    summary_path = run_dir / SUMMARY_JSON
    per_path = run_dir / PER_QUERY_JSONL
    if not summary_path.is_file() or not per_path.is_file():
        return _die(f"missing {summary_path.name} or {per_path.name} in {run_dir} — run `score` first")
    provenance = _load_json(Path(args.provenance))
    summary = _load_json(summary_path)

    code_sha = args.code_sha
    if not code_sha:
        try:
            code_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT, capture_output=True, text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return _die("no --code-sha and git rev-parse HEAD failed")

    if args.track == "P1":
        # counts + digest come from the frozen plan file; no id lists needed here
        doc = read_plan_file(Path(args.prepare) / PLAN_JSON)
        plan_doc = doc["plan"]
        query_count = int(plan_doc["query_count"])
        corpus_count = int(plan_doc["corpus_count"])
        plan_digest = str(doc["plan_digest"])
        track = "P1"
    else:
        if not args.records:
            return _die("P2 record needs --records to reconstruct the plan")
        recs, _ = load_records(args.records, expected_sha256=args.records_sha256)
        p2 = build_p2_plan(
            records=recs,
            image_artifact_sha256=args.image_sha256 or "0" * 64,
            config_digest=drv.config_digest(),
            strict=not args.lenient,
        )
        query_count = len(p2.query_ids)
        corpus_count = len(p2.corpus_ids)
        plan_digest = p2.digest
        track = "P2"

    outputs = {
        "summary_json": str(summary_path),
        "summary_sha256": sha256_file(summary_path),
        "per_query_jsonl": str(per_path),
        "per_query_sha256": sha256_file(per_path),
    }
    try:
        record = drv.make_record(
            track=track,
            claim_scope=args.claim_scope,
            arm=args.arm,
            provenance=provenance,
            query_count=query_count,
            corpus_count=corpus_count,
            outputs=outputs,
            code_sha=code_sha,
            config_digest=drv.config_digest(),
            plan_digest=plan_digest,
            wall_clock_s=args.wall_clock_s,
        )
    except (drv.DriverError, M1Error) as exc:
        return _die(f"record: {exc}")

    ledger_path = run_dir / RECORDS_JSONL
    with ledger_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
    return _emit(
        {
            "stage": "record",
            "run_id": record.run_id,
            "claim_scope": record.claim_scope,
            "ledger": str(ledger_path),
            "record_sha256": hashlib.sha256(
                json.dumps(record.to_dict(), sort_keys=True).encode()
            ).hexdigest(),
        }
    )


def cmd_report(args) -> int:
    """Render the S4 report from evidence on disk — no number without a digest."""
    from m1.eval import report as rep

    run_dir = Path(args.run_dir)
    summary = _load_json(run_dir / SUMMARY_JSON)
    provenance = _load_json(Path(args.provenance))
    try:
        text = rep.render_report(
            track=args.track,
            summary=summary,
            provenance=provenance,
            verification=list(args.verification or []),
            deviations=list(args.deviation or []),
        )
    except (rep.ReportError, M1Error) as exc:
        return _die(f"report: {exc}")
    target = rep.write_report(run_dir / "report.md", text)
    return _emit(
        {
            "stage": "report",
            "path": str(target),
            "report_sha256": rep.report_digest(text),
            "verification_entries": len(args.verification or []),
        }
    )


def cmd_labels(args) -> int:
    """Extract {filename: glaucoma} from the dataset NPZs for a split (post-freeze)."""
    from m1.data.npz import NpzError, read_small_array

    recs, _ = load_records(args.records, expected_sha256=args.records_sha256)
    entries = recs.of_split(args.split) if args.split != "all" else recs.entries
    root = Path(args.dataset)
    labels: dict[str, int] = {}
    problems: list[str] = []
    for entry in entries:
        path = root / entry.filename
        if not path.is_file():
            problems.append(f"missing {entry.filename}")
            continue
        try:
            values = read_small_array(path, "glaucoma.npy")
        except NpzError as exc:
            problems.append(str(exc))
            continue
        if len(values) != 1 or values[0] not in (0, 1):
            problems.append(f"{entry.filename}: glaucoma={values!r} not a 0/1 scalar")
            continue
        labels[entry.filename] = int(values[0])
    if problems:
        return _die(f"labels: {len(problems)} problem(s), first: {problems[0]}")
    out_path, digest = _write_json(Path(args.out), labels)
    return _emit(
        {
            "stage": "labels",
            "split": args.split,
            "count": len(labels),
            "positives": sum(labels.values()),
            "out": str(out_path),
            "sha256": digest,
        }
    )


def cmd_verify_results(args) -> int:
    """Recompute output digests and compare them with the recorded run record."""
    run_dir = Path(args.run_dir)
    ledger_path = run_dir / RECORDS_JSONL
    if not ledger_path.is_file():
        return _die(f"missing {ledger_path} — run `record` first")
    records = [
        json.loads(line)
        for line in ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        return _die("record ledger is empty")
    record = records[-1]
    outputs = record.get("outputs", {})
    problems: list[str] = []
    for key, sha_key in (
        ("summary_json", "summary_sha256"),
        ("per_query_jsonl", "per_query_sha256"),
    ):
        path = outputs.get(key)
        expected = outputs.get(sha_key)
        if not path or not expected:
            problems.append(f"record carries no {key}")
            continue
        target = Path(path)
        if not target.is_file():
            problems.append(f"missing {key}: {target}")
            continue
        actual = sha256_file(target)
        if actual.lower() != str(expected).lower():
            problems.append(
                f"{target.name}: digest {actual[:12]}… != recorded {str(expected)[:12]}…"
            )
    rankings_path = run_dir / RANKINGS_JSONL
    if rankings_path.is_file():
        try:
            _rankings, meta = load_rankings(rankings_path)
        except M1Error as exc:
            problems.append(f"rankings: {exc}")
        else:
            if record.get("plan_digest") and meta.get("plan_digest") != record["plan_digest"]:
                problems.append(
                    f"rankings plan {str(meta.get('plan_digest'))[:12]}… != record "
                    f"{str(record['plan_digest'])[:12]}…"
                )
    return _emit(
        {
            "stage": "verify-results",
            "run_id": record.get("run_id"),
            "ok": not problems,
            "problems": problems,
        },
        code=2 if problems else 0,
    )


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m1_s4",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, fn, **kwargs):
        p = sub.add_parser(name, **kwargs)
        p.set_defaults(fn=fn)
        return p

    p = add("preflight", cmd_preflight, help="environment + artefact readiness")
    p.add_argument("--prepare", default=None)
    p.add_argument("--records", default=None)
    p.add_argument("--records-sha256", default=None)
    p.add_argument("--annotations", default=None)
    p.add_argument("--image-emb", default=None)
    p.add_argument("--image-sha256", default=None)
    p.add_argument("--text-emb", default=None)
    p.add_argument("--text-sha256", default=None)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--require-numpy", action="store_true")

    p = add("verify", cmd_verify, help="plan digest + pair manifest validation")
    p.add_argument("--prepare", required=True)
    p.add_argument("--records", default=None)
    p.add_argument("--records-sha256", default=None)
    p.add_argument("--annotations", default=None)
    p.add_argument("--text-emb", default=None)

    p = add("plan", cmd_plan, help="validate a plan against the protocol")
    p.add_argument("--track", choices=("P1", "P2"), required=True)
    p.add_argument("--prepare", default=None)
    p.add_argument("--records", default=None)
    p.add_argument("--records-sha256", default=None)
    p.add_argument("--annotations", default=None)
    p.add_argument("--image-sha256", default=None)
    p.add_argument(
        "--lenient",
        action="store_true",
        help="allow non-production counts (tests; applies to P2 — a P1 plan is "
        "always validated against the production shape)",
    )

    p = add("bench", cmd_bench, help="P1-shaped ranking benchmark (image queries × text corpus)")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--corpus", type=int, default=2000)
    p.add_argument("--queries", type=int, default=100)
    p.add_argument("--dim", type=int, default=config.EMBED_DIM)
    p.add_argument("--seed", type=int, default=20251219)
    p.add_argument("--sample-seed", type=int, default=20251219)
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--chunk-rows", type=int, default=64)
    p.add_argument("--image-emb", default=None)
    p.add_argument("--image-sha256", default=None)
    p.add_argument("--text-emb", default=None)
    p.add_argument("--text-sha256", default=None)

    p = add("rank", cmd_rank, help="run/resume the sharded ranking pass")
    p.add_argument("--track", choices=("P1", "P2"), required=True)
    p.add_argument("--prepare", default=None)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--records", default=None)
    p.add_argument("--records-sha256", default=None)
    p.add_argument("--annotations", default=None)
    p.add_argument("--image-emb", default=None)
    p.add_argument("--image-sha256", default=None)
    p.add_argument("--text-emb", default=None)
    p.add_argument("--backend", choices=("stdlib", "numpy"), default="stdlib")
    p.add_argument("--max-shards", type=int, default=None)
    p.add_argument("--status", action="store_true")
    p.add_argument("--authorize", default=None)
    p.add_argument("--lenient", action="store_true")

    p = add("score", cmd_score, help="score a finalised ranking → summary.json")
    p.add_argument("--track", choices=("P1", "P2"), required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--prepare", default=None)
    p.add_argument("--records", default=None)
    p.add_argument("--records-sha256", default=None)
    p.add_argument("--annotations", default=None)
    p.add_argument("--image-sha256", default=None)
    p.add_argument("--corpus-labels", default=None)
    p.add_argument("--test-labels", default=None)
    p.add_argument("--lenient", action="store_true")

    p = add("record", cmd_record, help="build + append the retrieval run record")
    p.add_argument("--track", choices=("P1", "P2"), required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--prepare", default=None)
    p.add_argument("--provenance", required=True)
    p.add_argument("--claim-scope", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--code-sha", default=None)
    p.add_argument("--records", default=None)
    p.add_argument("--records-sha256", default=None)
    p.add_argument("--image-sha256", default=None)
    p.add_argument("--wall-clock-s", type=float, default=0.0)
    p.add_argument("--lenient", action="store_true")

    p = add("report", cmd_report, help="render report.md from evidence")
    p.add_argument("--track", choices=("P1", "P2"), required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--provenance", required=True)
    p.add_argument("--verification", action="append", default=[])
    p.add_argument("--deviation", action="append", default=[])

    p = add("labels", cmd_labels, help="extract glaucoma labels for a split (post-freeze)")
    p.add_argument("--dataset", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--records-sha256", default=None)
    p.add_argument("--split", choices=("train", "validation", "test", "all"), required=True)
    p.add_argument("--out", required=True)

    p = add("verify-results", cmd_verify_results, help="recompute output digests vs the record")
    p.add_argument("--run-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:  # argparse usage errors become refusal codes
        code = exc.code
        if code is None:
            return 0
        return int(code) if isinstance(code, int) else 2
    if args.command in ("rank", "score", "record") and args.track == "P1" and not args.prepare:
        return _die(f"{args.command} --track P1 needs --prepare (the frozen plan directory)")
    if args.command in ("rank", "score") and not getattr(args, "annotations", None):
        if getattr(args, "track", None) == "P1":
            return _die(
                f"{args.command} --track P1 needs --annotations (the CSV is the "
                "text-row authority the plan's ids are rebuilt from)"
            )
    try:
        return int(args.fn(args))
    except CliError as exc:
        return _die(str(exc))
    except M1Error as exc:
        return _die(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
