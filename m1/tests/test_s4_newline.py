"""G-RETR — a digest must describe the bytes that were actually persisted (S4.2/S4.4).

A recorded content digest is only worth its value if it is computed over the exact bytes
on disk. On Windows, text-mode writes translate "\\n" to "\\r\\n", so a digest taken over
the in-memory string describes a file that does not exist — and every shard then fails
its own integrity check on resume. This module pins the platform-independent behaviour:
it runs the real runner with the Windows newline policy emulated, and asserts that each
recorded digest equals the SHA-256 of the file bytes, that no CRLF reaches disk, and that
the reload path still re-verifies.

The write policy is emulated rather than mocked at the runner's expense: the runner is
exercised unchanged, and only `pathlib.Path.write_text` is given Windows semantics for
the duration of the test.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from m1.experiment import s4_driver as drv
from m1.retrieval import rank_run as rr
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


def _windows_write_text(original):
    """`Path.write_text` as Windows implements it: newline translation on write."""

    def write_text(self, data, encoding=None, errors=None, newline=None):
        if isinstance(data, str):
            return original(self, data.replace("\n", "\r\n"), encoding=encoding, errors=errors, newline="")
        return original(self, data, encoding=encoding, errors=errors, newline=newline)

    return write_text


def _plan() -> rr.RankingPlan:
    return rr.RankingPlan(
        track="P1",
        corpus_ids=tuple(range(10, 30)),
        query_ids=tuple(range(100_000, 100_006)),
        corpus_artifact_sha256="c" * 64,
        corpus_fingerprint=rr.plan_fingerprint(range(10, 30)),
        query_fingerprint=rr.plan_fingerprint(range(100_000, 100_006)),
        config_digest="d" * 64,
        k_store=rr.K_STORE,
        chunk_queries=3,
    )


def test_recorded_digests_describe_the_bytes_on_disk_under_windows_newlines() -> None:
    """Shards and rankings verify against their own bytes even when text mode would use CRLF."""
    plan = _plan()
    corpus_rows = fx.unit_rows(len(plan.corpus_ids), 8)
    query_rows = fx.unit_rows(len(plan.query_ids), 8)
    corpus = dict(zip(plan.corpus_ids, corpus_rows))
    queries = dict(zip(plan.query_ids, query_rows))

    original = Path.write_text
    Path.write_text = _windows_write_text(original)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            runner = rr.ChunkedRankRunner(tmp, plan, corpus_vectors=corpus, query_vectors=queries)
            assert runner.run()["state"] == "complete"
            meta = runner.finalize()

            shards = sorted((Path(tmp) / rr.SHARD_DIR).glob("shard-*.jsonl"))
            assert len(shards) == plan.shard_count
            for shard in shards:
                raw = shard.read_bytes()
                assert b"\r\n" not in raw, f"{shard.name}: CRLF reached disk; the digest would lie"
                recorded = json.loads(shard.with_suffix(".meta.json").read_text(encoding="utf-8"))
                assert recorded["content_sha256"] == hashlib.sha256(raw).hexdigest(), shard.name

            finalised = Path(tmp) / rr.RANKINGS_JSONL
            raw = finalised.read_bytes()
            assert b"\r\n" not in raw, "rankings.jsonl must be LF-terminated on every platform"
            assert meta["content_sha256"] == hashlib.sha256(raw).hexdigest()
            assert meta["bytes"] == len(raw)

            rankings, reloaded = rr.load_rankings(finalised)
            assert len(rankings) == len(plan.query_ids)
            assert reloaded["content_sha256"] == meta["content_sha256"]

            summary_path, digest = drv.write_summary(Path(tmp) / "run", {"track": "P1", "n": 6})
            summary_bytes = summary_path.read_bytes()
            assert b"\r\n" not in summary_bytes
            assert digest == hashlib.sha256(summary_bytes).hexdigest()
    finally:
        Path.write_text = original
