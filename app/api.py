"""FastAPI application factory — lazy, refusal-safe, thin over the stores.

``create_app`` is the only entrypoint. It imports FastAPI *inside the
function*: without the optional ``m1[app]`` extra it raises
:class:`AppUnavailableError` naming the install command, so importing this
module (or running the gates) never needs the service stack.

Endpoints (all digest-stamped, read-heavy groundwork):

* ``GET  /health``                          — liveness + which bindings exist
* ``GET  /runs``                            — result history (limit, newest first)
* ``GET  /runs/{run_id}``                   — one recorded run, digest re-checked
* ``GET  /runs/{run_id}/evidence/{query_id}`` — evidence inspection (needs an
  evidence source bound at factory time; 503-style refusal otherwise)
* ``POST /retrieve``                        — exact top-k over the bound corpus
  (needs a retrieval binding; the same refusal discipline)

The factory takes its collaborators as arguments (store, artifacts, evidence
source, retriever) so the research pipeline's objects can be passed in later
without this package importing ``m1.experiment`` at module scope.
"""

from __future__ import annotations

from typing import Any, Protocol


class AppUnavailableError(RuntimeError):
    """The service stack (FastAPI/uvicorn) is not installed here."""


class EvidenceSource(Protocol):
    def evidence(self, run_id: str, query_id: str) -> dict: ...


class Retriever(Protocol):
    def search(self, vector: list[float], *, k: int) -> dict: ...


def _require_fastapi():
    try:
        from fastapi import FastAPI  # type: ignore[import-not-found]
    except ImportError as exc:
        raise AppUnavailableError(
            "FastAPI is not installed — this layer is optional groundwork. "
            "Install it with: pip install 'm1[app]' (fastapi + uvicorn). "
            "The research pipeline (tools/m1_s4.py, tools/m1_verify.py) does "
            "not need it."
        ) from None
    return FastAPI


def create_app(
    *,
    store: Any,
    artifacts: Any | None = None,
    evidence_source: EvidenceSource | None = None,
    retriever: Retriever | None = None,
    title: str = "MMed-RAG M1 groundwork",
):
    """Build the ASGI app; every optional binding refuses by name when absent."""
    FastAPI = _require_fastapi()
    from fastapi import HTTPException  # type: ignore[import-not-found]

    app = FastAPI(title=title, version="0.1.0")
    app.state.store = store
    app.state.artifacts = artifacts
    app.state.evidence_source = evidence_source
    app.state.retriever = retriever

    @app.get("/health")
    def health() -> dict:
        return {
            "ok": True,
            "store": type(store).__name__,
            "artifacts": None if artifacts is None else type(artifacts).__name__,
            "evidence_bound": evidence_source is not None,
            "retriever_bound": retriever is not None,
        }

    @app.get("/runs")
    def list_runs(limit: int = 100) -> list[dict]:
        try:
            rows = store.list(limit=limit)
        except Exception as exc:  # noqa: BLE001 - store errors become 4xx/5xx text
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return [
            {
                "run_id": row.run_id,
                "track": row.track,
                "stage": row.stage,
                "summary_sha256": row.summary_sha256,
                "created_at": row.created_at,
            }
            for row in rows
        ]

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        try:
            row = store.get(run_id)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=404, detail=str(exc)) from None
        return {
            "run_id": row.run_id,
            "track": row.track,
            "stage": row.stage,
            "summary": row.summary,
            "summary_sha256": row.summary_sha256,
            "created_at": row.created_at,
        }

    @app.get("/runs/{run_id}/evidence/{query_id}")
    def evidence(run_id: str, query_id: str) -> dict:
        if evidence_source is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "no evidence source bound — pass evidence_source= to "
                    "create_app() (rankings + corpus live with the pipeline, "
                    "not in this service)"
                ),
            )
        try:
            return evidence_source.evidence(run_id, query_id)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=404, detail=str(exc)) from None

    from pydantic import BaseModel  # type: ignore[import-not-found]

    class RetrieveRequest(BaseModel):  # noqa: N801 - fastapi convention
        vector: list[float]
        k: int = 15

    @app.post("/retrieve")
    def retrieve(body: RetrieveRequest) -> dict:
        if retriever is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "no retriever bound — pass retriever= to create_app() "
                    "(exact search runs over the pipeline's frozen embeddings)"
                ),
            )
        if not body.vector:
            raise HTTPException(status_code=400, detail="empty query vector")
        if not 1 <= body.k <= 100:
            raise HTTPException(
                status_code=400, detail=f"k must be in 1..100, got {body.k}"
            )
        try:
            return retriever.search(body.vector, k=body.k)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from None

    return app
