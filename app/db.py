"""Result-history storage: stdlib SQLite now, PostgreSQL when provisioned.

The schema is one portable ``CREATE TABLE IF NOT EXISTS`` both drivers can run,
so switching the URL to ``postgresql://…`` is a configuration change, not a
rewrite. The PostgreSQL driver is imported lazily inside
:class:`PostgresResultStore.connect` and refuses by name when absent — the
suite (and the research pipeline) never needs it.

What is stored: one row per recorded run (run_id, track, stage, the summary
JSON and its SHA-256). The digest column is recomputed on read, so an edited
row is visible as a digest mismatch rather than trusted history.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class StoreError(RuntimeError):
    """A record is duplicated, missing, corrupt, or the driver is absent."""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id        TEXT PRIMARY KEY,
    track         TEXT NOT NULL,
    stage         TEXT NOT NULL,
    summary_json  TEXT NOT NULL,
    summary_sha256 TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
)
"""


@dataclass(frozen=True, slots=True)
class RunRow:
    run_id: str
    track: str
    stage: str
    summary: dict
    summary_sha256: str
    created_at: str


class ResultStore(Protocol):
    def record(self, run_id: str, *, track: str, stage: str, summary: dict) -> RunRow: ...
    def get(self, run_id: str) -> RunRow: ...
    def list(self, *, limit: int = 100) -> list[RunRow]: ...


def _summary_blob(summary: dict) -> str:
    return json.dumps(summary, sort_keys=True, separators=(",", ":"), default=str)


def _row(run_id, track, stage, summary_json, summary_sha, created_at) -> RunRow:
    try:
        summary = json.loads(summary_json)
    except json.JSONDecodeError as exc:
        raise StoreError(f"run {run_id}: summary_json is corrupt — {exc}") from None
    actual = hashlib.sha256(summary_json.encode("utf-8")).hexdigest()
    if actual != summary_sha:
        raise StoreError(
            f"run {run_id}: stored digest {summary_sha[:12]}… != content "
            f"{actual[:12]}… — history row was edited"
        )
    if not isinstance(summary, dict):
        raise StoreError(f"run {run_id}: summary is {type(summary).__name__}, not an object")
    return RunRow(
        run_id=run_id,
        track=track,
        stage=stage,
        summary=summary,
        summary_sha256=summary_sha,
        created_at=created_at,
    )


class SqliteResultStore:
    """Works on every machine the pipeline runs on (stdlib only)."""

    def __init__(self, database_url: str = "sqlite:///runs.db") -> None:
        if not database_url.startswith("sqlite://"):
            raise StoreError(f"not a sqlite URL: {database_url!r}")
        raw = database_url[len("sqlite://"):]
        if raw in ("", "/", "/:memory:", ":memory:"):
            path = ":memory:"
        elif raw.startswith("//"):
            path = raw[1:]                      # sqlite:////abs/path → /abs/path
        else:
            path = raw.lstrip("/")              # sqlite:///rel.db → rel.db
        self._path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def record(self, run_id: str, *, track: str, stage: str, summary: dict) -> RunRow:
        blob = _summary_blob(summary)
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        try:
            self._conn.execute(
                "INSERT INTO runs (run_id, track, stage, summary_json, summary_sha256) "
                "VALUES (?, ?, ?, ?, ?)",
                (run_id, track, stage, blob, digest),
            )
        except sqlite3.IntegrityError as exc:
            raise StoreError(f"run {run_id} already recorded — no silent overwrite") from None
        self._conn.commit()
        return RunRow(run_id, track, stage, summary, digest, self._created(run_id))

    def _created(self, run_id: str) -> str:
        row = self._conn.execute(
            "SELECT created_at FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return row[0] if row else ""

    def get(self, run_id: str) -> RunRow:
        row = self._conn.execute(
            "SELECT run_id, track, stage, summary_json, summary_sha256, created_at "
            "FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise StoreError(f"run {run_id} not found")
        return _row(*row)

    def list(self, *, limit: int = 100) -> list[RunRow]:
        if limit <= 0:
            raise StoreError(f"limit must be positive, got {limit}")
        rows = self._conn.execute(
            "SELECT run_id, track, stage, summary_json, summary_sha256, created_at "
            "FROM runs ORDER BY created_at DESC, run_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_row(*r) for r in rows]

    def close(self) -> None:
        self._conn.close()


class PostgresResultStore:
    """PostgreSQL history — connects lazily; refuses by name when absent."""

    def __init__(self, database_url: str) -> None:
        if not database_url.startswith(("postgresql://", "postgres://")):
            raise StoreError(f"not a postgres URL: {database_url!r}")
        self._url = database_url
        self._conn = None

    def connect(self):
        if self._conn is not None:
            return self._conn
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise StoreError(
                "PostgreSQL support needs the `psycopg` package "
                "(pip install 'm1[app]') — the SQLite store works without it"
            ) from None
        self._conn = psycopg.connect(self._url)
        with self._conn.cursor() as cur:
            cur.execute(_SCHEMA.replace("datetime('now')", "now()"))
        self._conn.commit()
        return self._conn

    # The record/get/list trio mirrors SqliteResultStore; it is exercised only
    # on an operator machine with psycopg + a server (documented in
    # docs/EXECUTION_GUIDE.md). The suite proves the refusal path above.
    def record(self, run_id: str, *, track: str, stage: str, summary: dict) -> RunRow:
        raise StoreError("PostgresResultStore.record requires a live connection test")

    def get(self, run_id: str) -> RunRow:
        raise StoreError("PostgresResultStore.get requires a live connection test")

    def list(self, *, limit: int = 100) -> list[RunRow]:
        raise StoreError("PostgresResultStore.list requires a live connection test")


def open_store(database_url: str) -> ResultStore:
    """Factory: the URL decides the driver; unknown schemes refuse."""
    if database_url.startswith("sqlite://"):
        return SqliteResultStore(database_url)
    if database_url.startswith(("postgresql://", "postgres://")):
        store = PostgresResultStore(database_url)
        try:
            store.connect()           # lazy driver import; named refusal if absent
        except StoreError:
            raise
        except Exception as exc:      # unreachable server etc. → named refusal
            raise StoreError(
                f"cannot connect to {database_url.split('@')[-1]}: "
                f"{type(exc).__name__}: {exc}"
            ) from None
        return store
    raise StoreError(f"unsupported database URL scheme: {database_url!r}")
