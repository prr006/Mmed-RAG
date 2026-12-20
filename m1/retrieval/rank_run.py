"""Resumable, chunked ranking runner with top-``K_STORE`` persistence (S4.2).

Why a runner at all: the confirmatory passes are 40 minutes (P1) and 11.5 minutes (P2)
of single-core work on the reference path, and a laptop that sleeps, throttles or is
interrupted must not have to start over. The design is therefore *sharded and
resumable* rather than long-running:

* the query axis is cut into shards of ``chunk_queries`` queries;
* each shard is written with its own digest, plan digest and query range;
* resuming validates every existing shard and continues from the first gap;
* finalisation refuses unless the shards cover exactly ``[0, n_queries)``.

Determinism is the point: a resumed run must produce a byte-identical
``rankings.jsonl`` to one run in a single pass. That holds because each shard is
computed from the same immutable inputs with the same deterministic search, and
because concatenation is ordered by shard index. Nothing is carried between shards.

**Depth.** ``K_STORE`` is derived, not chosen: it is the deepest position any
approved consumer reads. R@10 / MRR@10 (``RETR_KMAX``), the D16 arms (``K_MAX``), the
X-C5 sweep (``K_MAX_SWEEP``) and arm C's grid all read at most that many descending
scores — and both adaptive walks read **at most ``k_max`` values**, never
``k_max + 1``, because their loops stop at ``min(k_max, len(values)) - 1``.
``test_s4_rank_run`` proves the equivalence rather than trusting this comment.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from m1 import config
from m1.data.schema import M1Error
from m1.retrieval.corpus import SearchOutcome
from m1.retrieval.numpy_backend import search_auto
from m1.retrieval.ranking import Ranked

#: Depth a stored ranking must carry. Derived from every approved consumer.
K_STORE: int = max(
    config.RETR_KMAX,        # R@10 / MRR@10 (D18)
    config.K_MAX,            # D16 adaptive arms
    max(config.K_MAX_SWEEP), # X-C5 empirical-cliff sweep
    max(config.K_GRID),      # D16 arm C
    config.PRIMARY_K,        # D17 top-5 kNN
)

TRACKS: tuple[str, ...] = ("P1", "P2")

RANKINGS_META = "rankings.meta.json"
RANKINGS_JSONL = "rankings.jsonl"
SHARD_DIR = "shards"


class RankRunError(M1Error):
    """A ranking run cannot start, resume or finalise as asked."""


def _canonical(payload: Mapping[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class RankingPlan:
    """Everything that determines the ranking, and nothing that does not."""

    track: str
    corpus_ids: tuple[int, ...]
    query_ids: tuple[int, ...]
    corpus_artifact_sha256: str
    corpus_fingerprint: str  # digest over (id, row) pairs of the corpus
    query_fingerprint: str   # digest over the ordered query ids
    config_digest: str
    k_store: int = K_STORE
    chunk_queries: int = config.CHUNK_ROWS
    metric: str = "cosine"
    tie_break: str = "score_desc,id_asc"

    def __post_init__(self) -> None:
        if self.track not in TRACKS:
            raise RankRunError(f"track {self.track!r} not in {TRACKS}")
        if self.k_store < K_STORE:
            raise RankRunError(
                f"k_store={self.k_store} is below the depth every approved consumer needs "
                f"({K_STORE}); a stored ranking that is too short cannot be re-derived"
            )
        if self.chunk_queries < 1:
            raise RankRunError("chunk_queries must be >= 1")
        if not self.query_ids:
            raise RankRunError("no queries to rank")
        if not self.corpus_ids:
            raise RankRunError("empty corpus")
        if len(set(self.corpus_ids)) != len(self.corpus_ids):
            raise RankRunError("duplicate corpus ids")
        if len(set(self.query_ids)) != len(self.query_ids):
            raise RankRunError("duplicate query ids")
        if set(self.corpus_ids) & set(self.query_ids):
            raise RankRunError(
                "corpus and query ids overlap; a query would neighbour itself (D17)"
            )
        if self.metric not in ("cosine", "ip"):
            raise RankRunError(f"unknown metric {self.metric!r}")
        if self.tie_break != "score_desc,id_asc":
            raise RankRunError(f"tie_break {self.tie_break!r} != 'score_desc,id_asc'")

    def to_dict(self) -> dict:
        return {
            "track": self.track,
            "corpus_count": len(self.corpus_ids),
            "query_count": len(self.query_ids),
            "corpus_artifact_sha256": self.corpus_artifact_sha256,
            "corpus_fingerprint": self.corpus_fingerprint,
            "query_fingerprint": self.query_fingerprint,
            "config_digest": self.config_digest,
            "k_store": self.k_store,
            "chunk_queries": self.chunk_queries,
            "metric": self.metric,
            "tie_break": self.tie_break,
        }

    @property
    def digest(self) -> str:
        return _sha256_text(_canonical(self.to_dict()))

    @property
    def shard_count(self) -> int:
        return (len(self.query_ids) + self.chunk_queries - 1) // self.chunk_queries


@dataclass(frozen=True, slots=True)
class ShardMeta:
    index: int
    query_start: int
    query_stop: int
    rows: int
    content_sha256: str
    boundary_ties: int
    plan_digest: str

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "query_start": self.query_start,
            "query_stop": self.query_stop,
            "rows": self.rows,
            "content_sha256": self.content_sha256,
            "boundary_ties": self.boundary_ties,
            "plan_digest": self.plan_digest,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ShardMeta":
        return cls(
            index=int(payload["index"]),
            query_start=int(payload["query_start"]),
            query_stop=int(payload["query_stop"]),
            rows=int(payload["rows"]),
            content_sha256=str(payload["content_sha256"]),
            boundary_ties=int(payload["boundary_ties"]),
            plan_digest=str(payload["plan_digest"]),
        )


def _write_lf_bytes(path: Path, text: str) -> bytes:
    """Write UTF-8 with LF endings on every platform, and return the bytes written.

    A content digest must be a property of the exact file bytes, so the write cannot
    depend on the platform's newline translation: Windows text mode turns "\n" into
    "\r\n", which would make the recorded digest disagree with the file it describes.
    """
    data = text.encode("utf-8")
    path.write_bytes(data)
    return data


def _shard_paths(directory: Path, index: int) -> tuple[Path, Path]:
    shards = directory / SHARD_DIR
    return (shards / f"shard-{index:05d}.jsonl", shards / f"shard-{index:05d}.meta.json")


def _encode_row(query_id: int, ranked: Sequence[Ranked], boundary_tie: bool) -> str:
    return _canonical(
        {
            "q": int(query_id),
            "bt": bool(boundary_tie),
            "r": [[int(row.item_id), repr(float(row.score))] for row in ranked],
        }
    )


class ChunkedRankRunner:
    """Run or resume a sharded ranking pass over an immutable corpus."""

    def __init__(
        self,
        directory: str | Path,
        plan: RankingPlan,
        *,
        corpus_vectors: Mapping[int, Sequence[float]],
        query_vectors: Mapping[int, Sequence[float]],
        backend: str = "stdlib",
    ) -> None:
        from m1.retrieval.numpy_backend import BACKENDS  # local: keeps import light

        if backend not in BACKENDS:
            raise RankRunError(f"unknown backend {backend!r}; known: {BACKENDS}")
        self.directory = Path(directory)
        self.plan = plan
        self.backend = backend
        self._corpus = {int(k): tuple(float(x) for x in v) for k, v in corpus_vectors.items()}
        self._queries = {int(k): tuple(float(x) for x in v) for k, v in query_vectors.items()}

        # A runner built with no vectors at all is status/finalize-only: it can
        # read and verify shards, but never write one (see run()).
        self._status_only = not self._corpus and not self._queries
        if self._status_only:
            return

        missing_corpus = [i for i in plan.corpus_ids if i not in self._corpus]
        missing_queries = [i for i in plan.query_ids if i not in self._queries]
        if missing_corpus:
            raise RankRunError(f"corpus vectors missing for ids {missing_corpus[:3]}")
        if missing_queries:
            raise RankRunError(f"query vectors missing for ids {missing_queries[:3]}")

        dims = {len(v) for v in self._corpus.values()} | {len(v) for v in self._queries.values()}
        if len(dims) != 1:
            raise RankRunError(f"mixed dimensions in the plan inputs: {sorted(dims)}")

    # ------------------------------------------------------------------ state
    @property
    def shard_dir(self) -> Path:
        return self.directory / SHARD_DIR

    def shards(self) -> list[ShardMeta]:
        """Validate and return the shards already on disk, in index order."""
        if not self.shard_dir.is_dir():
            return []
        metas: list[ShardMeta] = []
        for path in sorted(self.shard_dir.glob("shard-*.meta.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            meta = ShardMeta.from_dict(raw)
            if meta.plan_digest != self.plan.digest:
                raise RankRunError(
                    f"{path.name}: plan digest {meta.plan_digest[:12]}… does not match this plan "
                    f"({self.plan.digest[:12]}…) — refusing to mix results from two plans"
                )
            shard_backend = str(raw.get("backend", "stdlib"))
            if shard_backend != self.backend:
                raise RankRunError(
                    f"{path.name}: shard was produced by backend {shard_backend!r} but "
                    f"this run requests {self.backend!r} — refusing to mix backends "
                    "in one ranking"
                )
            content_path, _ = _shard_paths(self.directory, meta.index)
            if not content_path.is_file():
                raise RankRunError(f"{path.name}: content file missing — partial shard on disk")
            actual = hashlib.sha256(content_path.read_bytes()).hexdigest()
            if actual != meta.content_sha256:
                raise RankRunError(
                    f"{path.name}: content digest {actual[:12]}… != recorded "
                    f"{meta.content_sha256[:12]}… — refusing a corrupted shard"
                )
            metas.append(meta)

        metas.sort(key=lambda m: m.index)
        expected_start = 0
        for position, meta in enumerate(metas):
            if meta.index != position:
                raise RankRunError(f"shard indexes are not contiguous: {meta.index} at position {position}")
            if meta.query_start != expected_start:
                raise RankRunError(
                    f"shard {meta.index} starts at query {meta.query_start}, expected {expected_start}"
                )
            expected_start = meta.query_stop
        if expected_start > len(self.plan.query_ids):
            raise RankRunError(
                f"shards cover {expected_start} queries but the plan has {len(self.plan.query_ids)}"
            )
        return metas

    def status(self) -> dict:
        try:
            metas = self.shards()
        except RankRunError as exc:
            return {"state": "refused", "reason": str(exc), "plan_digest": self.plan.digest}
        done = metas[-1].query_stop if metas else 0
        total = len(self.plan.query_ids)
        return {
            "state": "complete" if done == total else ("partial" if done else "empty"),
            "plan_digest": self.plan.digest,
            "shards_done": len(metas),
            "shards_total": self.plan.shard_count,
            "queries_done": done,
            "queries_total": total,
        }

    # -------------------------------------------------------------------- run
    def run(self, *, max_shards: int | None = None) -> dict:
        """Complete shards until done or until ``max_shards`` more have been written."""
        if self._status_only:
            raise RankRunError(
                "this runner holds no vectors (status/finalize only) — construct it "
                "with corpus_vectors and query_vectors to rank"
            )
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        existing = self.shards()
        written = 0
        for index in range(len(existing), self.plan.shard_count):
            if max_shards is not None and written >= max_shards:
                break
            self._run_shard(index)
            written += 1
        return self.status() | {"shards_written": written}

    def _run_shard(self, index: int) -> ShardMeta:
        start = index * self.plan.chunk_queries
        stop = min(start + self.plan.chunk_queries, len(self.plan.query_ids))
        query_ids = self.plan.query_ids[start:stop]

        # Ask for one extra candidate so the k / k+1 boundary can be tested. The extra
        # row is never stored; it exists only to answer "is this cut ambiguous?".
        depth = self.plan.k_store + 1 if len(self.plan.corpus_ids) > self.plan.k_store else self.plan.k_store
        outcome: SearchOutcome = search_auto(
            self.plan.corpus_ids,
            [self._corpus[i] for i in self.plan.corpus_ids],
            [self._queries[i] for i in query_ids],
            depth,
            backend=self.backend,
            chunk_rows=self.plan.chunk_queries,
            metric=self.plan.metric,
        )

        lines: list[str] = []
        ties = 0
        for offset, query_id in enumerate(query_ids):
            ranked = outcome.results[offset]
            boundary_tie = (
                len(ranked) > self.plan.k_store
                and ranked[self.plan.k_store - 1].score == ranked[self.plan.k_store].score
            )
            ties += int(boundary_tie)
            lines.append(_encode_row(query_id, ranked[: self.plan.k_store], boundary_tie))

        body = "\n".join(lines) + "\n"
        content_path, meta_path = _shard_paths(self.directory, index)
        content_path.parent.mkdir(parents=True, exist_ok=True)
        body_bytes = _write_lf_bytes(content_path, body)
        meta = ShardMeta(
            index=index,
            query_start=start,
            query_stop=stop,
            rows=len(lines),
            content_sha256=hashlib.sha256(body_bytes).hexdigest(),
            boundary_ties=ties,
            plan_digest=self.plan.digest,
        )
        meta_payload = meta.to_dict() | {"backend": self.backend}
        _write_lf_bytes(meta_path, json.dumps(meta_payload, indent=2, sort_keys=True) + "\n")
        return meta

    # --------------------------------------------------------------- finalise
    def finalize(self) -> dict:
        """Refuse partial coverage, then write ``rankings.jsonl`` and its meta."""
        metas = self.shards()
        total = len(self.plan.query_ids)
        covered = metas[-1].query_stop if metas else 0
        if covered != total:
            raise RankRunError(
                f"only {covered} of {total} queries are ranked — partial results are never "
                "accepted; finish the remaining shards first"
            )

        self.directory.mkdir(parents=True, exist_ok=True)
        body_parts: list[bytes] = []
        for meta in metas:
            content_path, _ = _shard_paths(self.directory, meta.index)
            body_parts.append(content_path.read_bytes())
        body_bytes = b"".join(body_parts)
        target = self.directory / RANKINGS_JSONL
        target.write_bytes(body_bytes)

        payload = {
            "schema": "m1.s4.rankings/1",
            "plan": self.plan.to_dict(),
            "plan_digest": self.plan.digest,
            "k_store": self.plan.k_store,
            "backend": self.backend,
            "queries": total,
            "corpus": len(self.plan.corpus_ids),
            "boundary_ties": sum(m.boundary_ties for m in metas),
            "shards": [m.to_dict() for m in metas],
            "content_sha256": hashlib.sha256(body_bytes).hexdigest(),
            "bytes": len(body_bytes),
        }
        _write_lf_bytes(
            self.directory / RANKINGS_META, json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
        return payload


def load_rankings(path: str | Path) -> tuple[dict[str, list[tuple[int, float]]], dict]:
    """Read a finalised ``rankings.jsonl`` plus its meta, keyed by query id string."""
    target = Path(path)
    meta_path = target.parent / RANKINGS_META
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw = target.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != meta["content_sha256"]:
        raise RankRunError(
            f"{target.name}: digest {actual[:12]}… != recorded {meta['content_sha256'][:12]}…"
        )
    rankings: dict[str, list[tuple[int, float]]] = {}
    for line in raw.decode("utf-8").splitlines():
        row = json.loads(line)
        rankings[str(row["q"])] = [(int(i), float(s)) for i, s in row["r"]]
    if len(rankings) != meta["queries"]:
        raise RankRunError(
            f"{target.name}: {len(rankings)} rows but meta declares {meta['queries']} queries"
        )
    return rankings, meta


def plan_fingerprint(ids: Sequence[int]) -> str:
    """Stable digest over an id sequence, used for the corpus/query fingerprints."""
    return _sha256_text(_canonical({"ids": [int(i) for i in ids], "n": len(ids)}))
