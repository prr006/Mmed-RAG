"""Application groundwork tests — settings, artifacts, history store, API refusals.

GATE: G-APP. Stdlib harness (no pytest). FastAPI/psycopg are *optional*: the
tests prove both that the stdlib half works and that the optional half refuses
by name instead of crashing the gates.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import types
from pathlib import Path

from app.artifacts import ArtifactError, ArtifactStore
from app.db import PostgresResultStore, StoreError, open_store, SqliteResultStore
from app.settings import Settings, SettingsError, load_settings

GATE = "G-APP"

_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


@contextlib.contextmanager
def _psycopg_as(module: types.ModuleType | None):
    """Install ``module`` as ``psycopg`` (or block it with ``None``), then restore.

    ``app.db`` imports psycopg lazily inside ``connect()``, so the
    ``sys.modules`` entry *is* the driver surface: a fake module exercises the
    driver-present paths with no server, no credentials and no network, and
    ``None`` exercises the driver-absent path (``import psycopg`` raises
    ``ImportError``) whatever is actually installed on this machine. The real
    entry — present or absent — is restored verbatim on exit.
    """
    _missing = object()
    saved = sys.modules.get("psycopg", _missing)
    sys.modules["psycopg"] = module  # type: ignore[assignment]
    try:
        yield
    finally:
        if saved is _missing:
            sys.modules.pop("psycopg", None)
        else:
            sys.modules["psycopg"] = saved  # type: ignore[assignment]


class _FakeCursor:
    """Minimal cursor: records every executed statement on its connection."""

    def __init__(self, connection: "_FakeConnection") -> None:
        self._connection = connection

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def execute(self, sql: str) -> None:
        self._connection.executed.append(sql)


class _FakeConnection:
    """Minimal psycopg connection: ``cursor()`` + ``commit()``, nothing else."""

    def __init__(self) -> None:
        self.executed: list[str] = []
        self.commits = 0

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #
def test_settings_defaults_and_env_overrides() -> None:
    settings = load_settings(env={})
    assert settings.database_url == "sqlite:///runs.db"
    assert settings.is_sqlite and not settings.is_postgres
    custom = load_settings(
        env={
            "M1_APP_DATABASE_URL": "postgresql://user:pw@db/prod",
            "M1_APP_ARTIFACT_ROOT": "/data/artifacts",
        }
    )
    assert custom.is_postgres
    assert custom.artifact_root == "/data/artifacts"
    _raises(SettingsError, match="sqlite:// or postgresql://",
            fn=lambda: load_settings(env={"M1_APP_DATABASE_URL": "mysql://x"}))
    assert Settings().port == 8000


# --------------------------------------------------------------------------- #
# artifacts
# --------------------------------------------------------------------------- #
def test_artifact_store_roundtrip_and_tamper_refusal() -> None:
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="m1-app-art-"))
    store = ArtifactStore(root)
    payload = b"rankings-bytes"
    digest = store.put(payload)
    assert len(digest) == 64
    assert store.get(digest) == payload
    assert store.exists(digest)
    assert store.put(payload) == digest          # idempotent for same content

    # tamper: rewrite the stored file, read must refuse …
    target = root / digest[:2] / digest
    target.write_bytes(b"tampered!")
    _raises(ArtifactError, match="tampered", fn=lambda: store.get(digest))
    # … and a re-put of the original must not silently overwrite the collision
    _raises(ArtifactError, match="different content", fn=lambda: store.put(payload))

    other = store.put(b"another payload")
    assert other != digest
    assert store.get(other) == b"another payload"

    # bad digest shapes refuse before touching the filesystem
    _raises(ArtifactError, match="sha256", fn=lambda: store.get("nope"))
    _raises(ArtifactError, match="not found", fn=lambda: store.get("f" * 64))


# --------------------------------------------------------------------------- #
# result history (sqlite — the driver that works everywhere)
# --------------------------------------------------------------------------- #
def test_sqlite_store_records_lists_and_verifies_digests() -> None:
    store = SqliteResultStore("sqlite:///:memory:")
    row = store.record(
        "p1-abc", track="P1", stage="score", summary={"recall@1": 0.5}
    )
    import hashlib

    canonical = json.dumps({"recall@1": 0.5}, sort_keys=True, separators=(",", ":"))
    assert row.summary_sha256 == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    fetched = store.get("p1-abc")
    assert fetched.summary == {"recall@1": 0.5}
    assert fetched.track == "P1" and fetched.stage == "score"
    assert [r.run_id for r in store.list()] == ["p1-abc"]

    # duplicate run ids are refused, never overwritten
    _raises(StoreError, match="already recorded",
            fn=lambda: store.record("p1-abc", track="P1", stage="score", summary={}))
    # unknown run
    _raises(StoreError, match="not found", fn=lambda: store.get("ghost"))
    # bad limit
    _raises(StoreError, match="limit", fn=lambda: store.list(limit=0))
    # non-sqlite URL
    _raises(StoreError, match="not a sqlite",
            fn=lambda: SqliteResultStore("postgresql://x"))
    store.close()


def test_sqlite_store_refuses_edited_history_rows() -> None:
    store = SqliteResultStore("sqlite:///:memory:")
    store.record("r1", track="P2", stage="score", summary={"auroc": 0.9})
    # edit the stored JSON behind the store's back (digest now disagrees)
    store._conn.execute(
        "UPDATE runs SET summary_json = ? WHERE run_id = 'r1'",
        (json.dumps({"auroc": 1.0}),),
    )
    store._conn.commit()
    _raises(StoreError, match="edited", fn=lambda: store.get("r1"))
    store.close()


def test_open_store_refuses_unknown_schemes_and_absent_drivers() -> None:
    store = open_store("sqlite:///:memory:")
    assert isinstance(store, SqliteResultStore)
    store.close()
    _raises(StoreError, match="unsupported database URL",
            fn=lambda: open_store("redis://cache"))
    _raises(StoreError, match="not a postgres URL",
            fn=lambda: PostgresResultStore("sqlite:///runs.db"))

    # PostgreSQL paths are exercised against a fake driver in every
    # environment — never against a real server. The old version branched on
    # whether psycopg was installed and, when it was, called
    # ``open_store("postgresql://user:pw@localhost/prod")`` for real:
    # ``open_store`` connects eagerly, so the outcome (and therefore this
    # test) depended on whether a server happened to be listening on
    # localhost, and on its credentials — password-authentication failures
    # surfaced as ``cannot connect to …``, not the expected refusal.
    url = "postgresql://user:pw@localhost/prod"
    real_entry = sys.modules.get("psycopg", None)

    # driver absent (simulated): named refusal, via open_store and directly
    with _psycopg_as(None):
        _raises(StoreError, match="needs the `psycopg` package",
                fn=lambda: open_store(url))
        _raises(StoreError, match="needs the `psycopg` package",
                fn=lambda: PostgresResultStore(url).connect())

    # driver present, server refuses (simulated auth failure): the raw driver
    # error is wrapped in a named StoreError, the password never echoed
    calls: list[str] = []

    class SimulatedAuthError(Exception):
        pass

    refusing = types.ModuleType("psycopg")

    def refusing_connect(seen_url: str) -> None:
        calls.append(seen_url)
        raise SimulatedAuthError("synthetic password authentication failure")

    refusing.connect = refusing_connect  # type: ignore[attr-defined]
    with _psycopg_as(refusing):
        exc = _raises(StoreError, match="cannot connect to localhost/prod",
                      fn=lambda: open_store(url))
        assert "pw" not in str(exc)
    assert calls == [url]

    # driver present, connection succeeds (against the fake): the PG schema
    # runs exactly once with the ``now()`` default and one commit, and the
    # not-yet-implemented CRUD surface refuses by name
    connection = _FakeConnection()
    succeeding = types.ModuleType("psycopg")

    def succeeding_connect(seen_url: str) -> _FakeConnection:
        calls.append(seen_url)
        return connection

    succeeding.connect = succeeding_connect  # type: ignore[attr-defined]
    with _psycopg_as(succeeding):
        pg_store = open_store(url)
        assert isinstance(pg_store, PostgresResultStore)
        _raises(StoreError, match="live connection", fn=lambda: pg_store.list())
        _raises(StoreError, match="live connection", fn=lambda: pg_store.get("r1"))
        _raises(
            StoreError, match="live connection",
            fn=lambda: pg_store.record("r1", track="P1", stage="score", summary={}),
        )
    assert calls == [url, url]
    assert connection.commits == 1
    assert len(connection.executed) == 1
    assert "now()" in connection.executed[0]
    assert "datetime('now')" not in connection.executed[0]

    # the driver's real ``sys.modules`` entry (installed or not) is untouched
    assert sys.modules.get("psycopg", None) is real_entry


# --------------------------------------------------------------------------- #
# API factory — refusal without FastAPI, routes with it
# --------------------------------------------------------------------------- #
def test_importing_the_api_module_never_requires_fastapi() -> None:
    import app.api as api

    assert callable(api.create_app)
    assert api.AppUnavailableError


def test_create_app_refuses_by_name_without_fastapi() -> None:
    from app.api import AppUnavailableError, create_app

    store = SqliteResultStore("sqlite:///:memory:")
    try:
        if _HAS_FASTAPI:  # pragma: no cover - only on machines with the extra
            app = create_app(store=store)
            paths = {getattr(r, "path", None) for r in app.routes}
            assert "/health" in paths
            assert "/runs" in paths
            assert "/retrieve" in paths
            assert "/runs/{run_id}/evidence/{query_id}" in paths
        else:
            _raises(
                AppUnavailableError,
                lambda: create_app(store=store),
                match="m1[app]",
            )
    finally:
        store.close()


def test_optional_bindings_are_documented_in_the_refusal_surface() -> None:
    # The factory's signatures are the contract for the operator: collaborators
    # are passed in, never imported from the pipeline at module scope.
    from app.api import create_app
    import inspect

    params = inspect.signature(create_app).parameters
    assert set(params) >= {"store", "artifacts", "evidence_source", "retriever"}
    assert params["store"].default is inspect.Parameter.empty   # required
