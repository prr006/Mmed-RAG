"""Explorer HTTP routes — thin validation + error mapping over the service.

Every endpoint is ``GET``-only and read-only: there is no route in this file
that can write to the dataset, a run directory, or the database. Service
errors map to stable HTTP statuses:

* :class:`ExplorerNotFound`     → 404 (unknown row, unranked query, missing file)
* :class:`ExplorerInvalid`      → 400 (bad parameter — caught before I/O)
* :class:`ExplorerUnavailable`  → 503 (missing/corrupt artifact or config)
* anything else                 → 500 with the message (never a silent default)
"""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from app.explorer import (
    DISCLAIMER,
    ExplorerError,
    ExplorerInvalid,
    ExplorerNotFound,
    ExplorerService,
    ExplorerUnavailable,
)

T = TypeVar("T")


def _map_errors(fn: Callable[[], T]) -> T:
    try:
        return fn()
    except ExplorerNotFound as exc:
        _raise(404, exc)
    except ExplorerInvalid as exc:
        _raise(400, exc)
    except ExplorerUnavailable as exc:
        _raise(503, exc)
    except ExplorerError as exc:
        _raise(500, exc)
    raise AssertionError("unreachable")


def _raise(status: int, exc: Exception) -> None:
    from fastapi import HTTPException  # type: ignore[import-not-found]

    raise HTTPException(status_code=status, detail=str(exc)) from None


def _as_bool(value: str, *, name: str) -> bool:
    raw = str(value).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off", ""):
        return False
    raise ExplorerInvalid(f"{name} must be 0|1 (or true|false), got {value!r}")


def register_explorer_routes(app: Any, service: ExplorerService) -> None:
    """Attach the ``/api/*`` explorer endpoints to a FastAPI app."""
    from fastapi import Response  # type: ignore[import-not-found]

    JSON_HEADERS = {"Cache-Control": "no-store"}
    IMAGE_HEADERS = {
        # Rankings and images are frozen artifacts: cache hard, they never change.
        "Cache-Control": "public, max-age=86400",
    }

    @app.get("/api/health")
    def api_health() -> dict:
        status = _map_errors(service.status)
        return {**status, "disclaimer": DISCLAIMER}

    @app.get("/api/dashboard")
    def api_dashboard() -> dict:
        data = _map_errors(service.dashboard)
        return Response(
            content=_json(data), media_type="application/json", headers=JSON_HEADERS
        )

    @app.get("/api/queries")
    def api_queries(search: str = "", offset: int = 0, limit: int = 50) -> dict:
        return _map_errors(
            lambda: service.list_queries(search=search, offset=offset, limit=limit)
        )

    @app.get("/api/queries/{row}")
    def api_query(row: int, meta: str = "0") -> dict:
        return _map_errors(
            lambda: service.query_detail(row, meta=_as_bool(meta, name="meta"))
        )

    @app.get("/api/queries/{row}/ranking")
    def api_ranking(row: int, k: int = 5, meta: str = "0") -> dict:
        return _map_errors(
            lambda: service.ranking(
                row, k=k, meta=_as_bool(meta, name="meta")
            )
        )

    @app.get("/api/records/{row}")
    def api_record(row: int, meta: str = "0") -> dict:
        return _map_errors(
            lambda: service.record_detail(row, meta=_as_bool(meta, name="meta"))
        )

    @app.get("/api/images/{row}")
    def api_image(row: int, size: str = "full") -> Response:
        payload = _map_errors(lambda: service.image_png(row, size=size))
        return Response(content=payload, media_type="image/png", headers=IMAGE_HEADERS)

    @app.get("/api/evaluation")
    def api_evaluation() -> dict:
        data = _map_errors(service.evaluation)
        return Response(
            content=_json(data), media_type="application/json", headers=JSON_HEADERS
        )

    @app.get("/api/dataset")
    def api_dataset(
        split: str = "", search: str = "", offset: int = 0, limit: int = 50
    ) -> dict:
        return _map_errors(
            lambda: service.dataset_items(
                split=split, search=search, offset=offset, limit=limit
            )
        )

    @app.get("/api/dataset/stats")
    def api_dataset_stats() -> dict:
        return _map_errors(service.dataset_stats)

    @app.get("/api/dataset/descriptor")
    def api_dataset_descriptor() -> dict:
        # WP8: spec-derived dataset descriptor (identity, splits, metadata
        # codebooks, labels/kinds, WP5 binding, WP6 tasks). Spec-only:
        # no artifact I/O, so this endpoint answers even on a bare tree.
        data = _map_errors(service.dataset_descriptor)
        return Response(
            content=_json(data), media_type="application/json", headers=JSON_HEADERS
        )


def _json(data: Any) -> bytes:
    import json

    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
