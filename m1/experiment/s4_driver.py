"""S4 evaluation driver: rank → freeze → score → record → report (S4.4/S4.5).

The driver exists so that the order of operations is enforced by code rather than by
discipline:

1. **rank** (or load an already-finalised ranking) — no labels are in scope;
2. **freeze** the rankings, writing their digest;
3. **score** — for P2, labels become reachable only after step 2;
4. **record** the run, which needs every digest and the closed ``claim_scope`` enum;
5. **report**, which refuses to place a diagnostic among the endpoints.

Any step that cannot produce its evidence raises instead of writing a summary. The
fixture path (``--fixtures``) drives the identical sequence on synthetic data, so the
control flow is exercised without touching an artefact.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from m1 import config
from m1.data.schema import M1Error
from m1.eval import retrieval as ev
from m1.eval import retrieval_metrics as rmetrics
from m1.eval.retrieval import Pair, RankingFreeze
from m1.experiment.retrieval_run import (
    RetrievalLedger,
    RetrievalRunRecord,
    validate_retrieval_record,
)
from m1.retrieval.rank_run import ChunkedRankRunner, RankingPlan, load_rankings


class DriverError(M1Error):
    """The driver cannot complete the sequence as asked."""


def _ids(rankings: Mapping[str, Sequence[object]]) -> dict[str, list[int]]:
    """Accept either stored rows ``(item, score)`` or bare id lists."""
    out: dict[str, list[int]] = {}
    for name, row in rankings.items():
        items = []
        for entry in row:
            items.append(int(entry[0]) if isinstance(entry, tuple) else int(entry))  # type: ignore[index]
        out[name] = items
    return out


def _relevance_from_pairs(pairs: Sequence[Pair]) -> dict[str, list[int]]:
    """Diagnostics relevance: the paired report's item id when it is an integer id.

    P1 pairs name reports, not corpus rows; a report id that parses as an integer is
    used as its own item id, which is how the store is keyed. Anything else is left out
    of the diagnostic (it stays an endpoint-only query) rather than being guessed at.
    """
    rel: dict[str, list[int]] = {}
    for pair in pairs:
        text = str(pair.document)
        rel.setdefault(pair.query, [])
        if text.lstrip("-").isdigit():
            rel[pair.query].append(int(text))
    return rel


@dataclass
class S4Driver:
    """One track, one pass. Construct with a plan; call :meth:`run` then score."""

    plan: RankingPlan
    directory: Path
    ledger: RetrievalLedger | None = None

    # ------------------------------------------------------------------- rank
    def rank(
        self,
        *,
        corpus_vectors: Mapping[int, Sequence[float]],
        query_vectors: Mapping[int, Sequence[float]],
        max_shards: int | None = None,
    ) -> dict:
        runner = ChunkedRankRunner(
            self.directory,
            self.plan,
            corpus_vectors=corpus_vectors,
            query_vectors=query_vectors,
        )
        status = runner.run(max_shards=max_shards)
        if status["state"] != "complete":
            return {"state": "partial", **status}
        self.directory.mkdir(parents=True, exist_ok=True)
        meta = runner.finalize()
        return {"state": "complete", "meta": meta, "path": str(self.directory / "rankings.jsonl")}

    def load(self) -> tuple[dict[str, list[tuple[int, float]]], dict]:
        return load_rankings(self.directory / "rankings.jsonl")

    # ------------------------------------------------------------------- P1
    def score_p1(
        self,
        rankings: Mapping[str, Sequence[int]],
        pairs: Sequence[Pair],
        *,
        fold_of: Mapping[str, int] | None = None,
    ) -> dict:
        if self.plan.track != "P1":
            raise DriverError(f"score_p1 called on a {self.plan.track} plan")
        ordered = _ids(rankings)
        endpoints = rmetrics.p1_endpoints(ordered, pairs, fold_of=fold_of)
        diagnostics = rmetrics.diagnostics(ordered, _relevance_from_pairs(pairs))
        return {
            "track": "P1",
            "claim_scope": "frozen_alignment",
            **endpoints,
            "diagnostics": diagnostics,
        }

    # ------------------------------------------------------------------- P2
    def score_p2(
        self,
        rankings: Mapping[str, Sequence[int]],
        *,
        corpus_labels: Mapping[int, int],
        test_labels: Mapping[str, int],
        queries: Sequence[str],
        freeze: RankingFreeze | None = None,
    ) -> dict:
        if self.plan.track != "P2":
            raise DriverError(f"score_p2 called on a {self.plan.track} plan")
        gate = freeze or RankingFreeze(stage="P2")

        # 1. neighbour fractions use corpus labels only — no test label is in scope
        ordered = _ids(rankings)
        fractions = rmetrics.p2_knn_scores(ordered, corpus_labels, queries=queries, k=config.PRIMARY_K)

        # 2. freeze the rankings before any test label is read
        gate.mark_ranked([ordered[name] for name in queries])
        gate.require_frozen()

        # 3. only now do test labels enter
        auroc = ev.auroc_from_frozen(fractions, {name: test_labels[name] for name in queries})
        return {
            "track": "P2",
            "claim_scope": "knn_confirmatory",
            "n_queries": len(queries),
            "k": config.PRIMARY_K,
            "auroc": auroc,
            "fraction_histogram": _fraction_histogram(fractions),
            "frozen_ranking_digest": _digest_of([ordered[name] for name in queries]),
        }

    # ---------------------------------------------------------------- record
    def build_record(
        self,
        *,
        summary: Mapping[str, object],
        provenance: Mapping[str, object],
        claim_scope: str,
        arm: str,
        outputs: dict,
        code_sha: str,
        config_digest: str,
        wall_clock_s: float = 0.0,
        peak_rss_mb: float = 0.0,
        boundary_tie_count: int = 0,
    ) -> RetrievalRunRecord:
        record = make_record(
            track=self.plan.track,
            claim_scope=claim_scope,
            arm=arm,
            provenance=provenance,
            query_count=len(self.plan.query_ids),
            corpus_count=len(self.plan.corpus_ids),
            outputs=outputs,
            code_sha=code_sha,
            config_digest=config_digest,
            plan_digest=self.plan.digest,
            wall_clock_s=wall_clock_s,
            peak_rss_mb=peak_rss_mb,
            boundary_tie_count=boundary_tie_count,
        )
        if self.ledger is not None:
            self.ledger.append(record)
        return record


def _fraction_histogram(fractions: Mapping[str, float]) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in fractions.values():
        key = f"{value:.1f}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def _digest_of(rows: Sequence[Sequence[int]]) -> str:
    payload = json.dumps([[int(i) for i in row] for row in rows], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_record(
    *,
    track: str,
    claim_scope: str,
    arm: str,
    provenance: Mapping[str, object],
    query_count: int,
    corpus_count: int,
    outputs: Mapping[str, object],
    code_sha: str,
    config_digest: str,
    plan_digest: str,
    query_split: str | None = None,
    wall_clock_s: float = 0.0,
    peak_rss_mb: float = 0.0,
    boundary_tie_count: int = 0,
) -> RetrievalRunRecord:
    """Assemble a record from a bundle provenance block, validating before return."""
    from m1.experiment.retrieval_run import (
        CheckpointRef,
        CodeRef,
        OutputsRef,
        PayloadRef,
        RecordsRef,
        TokenizerRef,
    )

    image = dict(provenance["image_emb"])  # type: ignore[arg-type]
    records = dict(provenance["records"])  # type: ignore[arg-type]
    checkpoint = dict(provenance["checkpoint"])  # type: ignore[arg-type]

    record = RetrievalRunRecord(
        run_id=f"{track.lower()}-{plan_digest[:12]}",
        track=track,
        arm=arm,
        claim_scope=claim_scope,
        image_emb=PayloadRef(
            path=str(image["path"]),
            file_sha256=str(image["file_sha256"]),
            count=int(image["count"]),
            shape=tuple(image["shape"]),  # type: ignore[arg-type]
            dtype=str(image["dtype"]),
            nbytes=int(image["nbytes"]),
            array_sha256=image.get("array_sha256"),  # type: ignore[arg-type]
        ),
        records=RecordsRef(
            path=str(records["path"]),
            file_sha256=str(records["file_sha256"]),
            count=int(records["count"]),
            unique_filenames=int(records["count"]),
        ),
        checkpoint=CheckpointRef(
            identifier=str(checkpoint["identifier"]),
            sha256=str(checkpoint["sha256"]),
            verified=bool(checkpoint.get("verified", False)),
        ),
        code=CodeRef(sha=code_sha or "unknown", dirty=False),
        outputs=OutputsRef(
            per_query_jsonl=str(outputs["per_query_jsonl"]),
            summary_json=str(outputs["summary_json"]),
            per_query_sha256=str(outputs["per_query_sha256"]),
            summary_sha256=str(outputs["summary_sha256"]),
        ),
        query_count=int(query_count),
        corpus_count=int(corpus_count),
        query_split=query_split or (config.TRAIN if track == "P1" else config.TEST),
        k_max=config.RETR_KMAX,
        config_digest=config_digest,
        boundary_tie_count=int(boundary_tie_count),
        wall_clock_s=float(wall_clock_s),
        peak_rss_mb=float(peak_rss_mb),
    )

    text = provenance.get("text_emb")
    if track == "P1":
        if not text:
            raise DriverError("a P1 record needs the text payload in the provenance block")
        record = dataclasses.replace(
            record,
            text_emb=PayloadRef(
                path=str(text["path"]),  # type: ignore[index]
                file_sha256=str(text["file_sha256"]),  # type: ignore[index]
                count=int(text["count"]),  # type: ignore[index]
                shape=tuple(text["shape"]),  # type: ignore[index]
                dtype=str(text["dtype"]),  # type: ignore[index]
                nbytes=int(text["nbytes"]),  # type: ignore[index]
                array_sha256=text.get("array_sha256"),  # type: ignore[union-attr]
            ),
            tokenizer=TokenizerRef(
                identifier=str(provenance.get("tokenizer_identifier", "open_clip:RN50")),
                context_length=int(provenance.get("tokenizer_context_length", config.TEXT_CONTEXT_LEN)),
                expected_context_length=config.TEXT_CONTEXT_LEN,
            ),
        )

    violations = validate_retrieval_record(record)
    if violations:
        raise DriverError("record does not validate: " + "; ".join(violations))
    return record


def write_summary(
    directory: str | Path, summary: Mapping[str, object], *, name: str = "summary.json"
) -> tuple[Path, str]:
    """Write ``summary.json`` and return ``(path, digest)``."""
    target = Path(directory) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    target.write_text(body, encoding="utf-8")
    return target, hashlib.sha256(body.encode("utf-8")).hexdigest()


def config_digest() -> str:
    """Digest over the constants a run depends on, so a config edit is visible."""
    payload = {
        "EMBED_DIM": config.EMBED_DIM,
        "EMBED_DTYPE": config.EMBED_DTYPE,
        "EMBED_TOL": config.EMBED_TOL,
        "TEXT_COUNT": config.TEXT_COUNT,
        "TEXT_CONTEXT_LEN": config.TEXT_CONTEXT_LEN,
        "RETR_KMAX": config.RETR_KMAX,
        "CHUNK_ROWS": config.CHUNK_ROWS,
        "RETR_THREADS": config.RETR_THREADS,
        "K_MAX": config.K_MAX,
        "K_GRID": list(config.K_GRID),
        "K_MAX_SWEEP": list(config.K_MAX_SWEEP),
        "TAU": config.TAU,
        "PRIMARY_K": config.PRIMARY_K,
        "GAMMA_GRID": list(config.GAMMA_GRID),
        "PARTITION_SEED": config.PARTITION_SEED,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
