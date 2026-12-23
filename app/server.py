"""Application entrypoint: groundwork factory + explorer API + static frontend.

Launch (PowerShell, from the repo root, inside ``.venv-s4``)::

    python -m app.server            # http://127.0.0.1:8000

or with uvicorn's factory protocol::

    uvicorn app.server:create_app --factory --host 0.0.0.0 --port 8000

Configuration is environment-only (see :mod:`app.settings`): on the
operator's Windows machine every default already points at the real files,
so no source edits are ever needed. ``M1_APP_DEMO=1`` builds the synthetic
fixture banner (tests/local demo only).

Read-only by construction: the result store opens in-memory unless the
operator explicitly sets ``M1_APP_DATABASE_URL``, and no explorer route can
write anywhere. Only the workbench (:mod:`app.workbench`, page ``/workbench``) writes: one
record per question, under the ``home`` of ``mmed.toml``.
"""

from __future__ import annotations

import os
from pathlib import Path

from app.settings import load_settings

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app():
    """Build the full ASGI app (uvicorn ``--factory`` compatible)."""
    from app import api  # lazy: raises AppUnavailableError naming the install

    settings = load_settings()

    # Result-history store: in-memory unless explicitly configured (a demo
    # browser session must not create a stray runs.db in the repo).
    if os.environ.get("M1_APP_DATABASE_URL"):
        from app.db import open_store

        store = open_store(settings.database_url)
    else:
        from app.db import SqliteResultStore

        store = SqliteResultStore("sqlite:///:memory:")

    app = api.create_app(store=store, title="MMed-RAG retrieval explorer")

    from app.explorer import ExplorerService
    from app.routes import register_explorer_routes

    register_explorer_routes(app, ExplorerService(settings))

    from app.workbench import Workbench, open_configured_project, register_workbench_routes

    register_workbench_routes(app, Workbench(open_configured_project))

    if not STATIC_DIR.is_dir():
        raise api.AppUnavailableError(
            f"static frontend directory missing: {STATIC_DIR} — "
            "the checkout appears incomplete"
        )
    from fastapi.staticfiles import StaticFiles  # type: ignore[import-not-found]

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    from fastapi.responses import FileResponse  # type: ignore[import-not-found]

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m app.server [--host H] [--port P]``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m app.server",
        description="Serve the MMed-RAG retrieval explorer (read-only).",
    )
    parser.add_argument("--host", default=None, help="bind address (default: settings)")
    parser.add_argument("--port", type=int, default=None, help="port (default: settings)")
    args = parser.parse_args(argv)

    settings = load_settings()
    host = args.host or settings.host
    port = args.port or settings.port

    try:
        import uvicorn  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "uvicorn is not installed — install with: pip install 'm1[app]' "
            "(or: pip install fastapi uvicorn)"
        ) from None

    print(f"MMed-RAG explorer on http://{host}:{port}  (read-only)")
    uvicorn.run(create_app(), host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
