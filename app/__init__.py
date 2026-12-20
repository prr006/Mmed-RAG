"""Application groundwork — FastAPI/PostgreSQL/artifact-storage, non-blocking.

This package is **infrastructure for the service layer**, deliberately kept
outside ``m1/`` so the research pipeline (stdlib-only, D29) never depends on
it. Importing these modules never requires FastAPI or a database driver:

* :mod:`app.settings` — env-driven configuration (stdlib);
* :mod:`app.artifacts` — content-addressed artifact storage (stdlib);
* :mod:`app.db` — result-history store with a stdlib SQLite implementation and
  a PostgreSQL implementation that refuses by name until ``psycopg`` exists;
* :mod:`app.api` — FastAPI app factory; ``create_app`` raises
  :class:`app.api.AppUnavailableError` with install instructions when FastAPI
  is absent, and every endpoint is a thin, digest-stamped wrapper over the
  stores above.

Nothing here can delay or break `python3 tools/m1_verify.py`: the gates import
this package only through its refusal-safe surface.
"""

from app.settings import Settings, load_settings

__all__ = ["Settings", "load_settings"]
