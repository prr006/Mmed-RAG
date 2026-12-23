"""The four-domain workbench: one image, one question, answers with and without retrieval.

It calls the same :class:`m1.multidomain.project.Project` as ``tools/mmed.py``. An answer can
take minutes on a small GPU, so a request starts a job and the page asks how far it is. One
job runs at a time: two would need two models in memory.

The rest of the app stays read-only. A job here writes its record under ``<home>/runs``.
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import threading
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping

from m1.data.schema import M1Error

ROOT = Path(__file__).resolve().parents[1]
MAX_IMAGE_BYTES = 30 * 1024 * 1024
MAX_QUESTION = 1000
MODES = {"both": ("no_rag", "rag"), "rag": ("rag",), "no_rag": ("no_rag",), "evidence": ()}


class BadRequest(ValueError):
    """The request itself is wrong."""


class Busy(RuntimeError):
    """A job is already running."""


class Workbench:
    """Holds the current job and the last finished one."""

    def __init__(self, open_project: Callable[[], Any]) -> None:
        #: Called for each job, so a changed configuration or a new index is picked up.
        self._open = open_project
        self._lock = threading.Lock()
        self._job: dict[str, Any] | None = None

    def status(self) -> dict[str, Any]:
        try:
            found = self._open().status()
        except M1Error as exc:
            return {"ready": False, "problem": str(exc)}
        indexed = [d for d, v in found["domains"].items() if v["index"]]
        return {**found, "ready": bool(indexed), "indexed": indexed,
                "problem": None if indexed else "no index yet; run tools/mmed.py index",
                "can_generate": all(found["generator"].values())}

    def start(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        from m1.multidomain.images import decode
        from m1.multidomain.index import UNIFIED
        from m1.multidomain.project import AUTO
        from m1.multidomain.retrieve import DIRECTIONS
        from m1.multidomain.schema import DOMAINS

        domain = str(payload.get("domain") or AUTO)
        if domain not in (AUTO, *DOMAINS, UNIFIED):
            raise BadRequest(f"unknown domain {domain!r}")
        question = str(payload.get("question") or "").strip()
        mode, direction = payload.get("mode", "both"), payload.get("direction") or None
        if mode not in MODES:
            raise BadRequest(f"mode must be one of {', '.join(MODES)}")
        if direction is not None and direction not in DIRECTIONS:
            raise BadRequest(f"direction must be one of {', '.join(DIRECTIONS)}")
        if not question and mode != "evidence":
            raise BadRequest("write a question")
        if len(question) > MAX_QUESTION:
            raise BadRequest(f"the question is longer than {MAX_QUESTION} characters")
        encoded = str(payload.get("image") or "")
        if len(encoded) > MAX_IMAGE_BYTES * 4 // 3 + 4:
            raise BadRequest("the image is larger than 30 MB")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise BadRequest("the image did not arrive intact") from None
        if not data:
            raise BadRequest("choose an image")
        try:
            image = decode(io.BytesIO(data))
        except M1Error as exc:
            raise BadRequest(str(exc)) from None

        job = {"id": uuid.uuid4().hex, "state": "running", "step": "Starting", "result": None,
               "error": None}
        with self._lock:
            if self._job and self._job["state"] == "running":
                raise Busy("another question is being answered; wait for it to finish")
            self._job = job
        threading.Thread(target=self._run, daemon=True, args=(
            job, image, data, question, domain, mode, direction,
        )).start()
        return {"id": job["id"]}

    def _run(self, job: dict[str, Any], image: Any, data: bytes, question: str, domain: str,
             mode: str, direction: str | None) -> None:
        import hashlib

        from m1.multidomain.retrieve import QueryIdentity

        try:
            job["result"] = self._open().answer(
                image, question, domain=domain, conditions=MODES[mode], direction=direction,
                # A corpus image given as the question must not be found as its own evidence.
                query=QueryIdentity(image_checksum=hashlib.sha256(data).hexdigest()),
                progress=lambda step: job.update(step=step))
            job["state"] = "done"
        except M1Error as exc:
            job.update(state="failed", error=str(exc))
        except Exception as exc:                         # the page must not wait for ever
            traceback.print_exc()
            job.update(state="failed", error=f"{type(exc).__name__}: {exc}")

    def job(self, job_id: str) -> dict[str, Any]:
        if not self._job or self._job["id"] != job_id:
            raise KeyError("no such job; only the last one is kept")
        return dict(self._job)

    def evidence_image(self, job_id: str, rank: int) -> bytes:
        """A PNG preview of a retrieved record's image."""
        from m1.multidomain.images import load_image

        retrieval = (self.job(job_id)["result"] or {}).get("retrieval") or {}
        candidates = retrieval.get("candidates", [])
        if not 1 <= rank <= len(candidates):
            raise KeyError("no such record")
        found = candidates[rank - 1]
        image = load_image(self._open().root(found["dataset"]), found["image_path"])
        image.thumbnail((320, 320))
        out = io.BytesIO()
        image.save(out, format="PNG")
        return out.getvalue()


def open_configured_project() -> Any:
    from m1.multidomain.project import CONFIG_NAME, Project, load_config

    return Project(load_config(Path(os.environ.get("MMED_CONFIG", ROOT / CONFIG_NAME))))


def register_workbench_routes(app: Any, workbench: Workbench) -> None:
    from fastapi import Body, HTTPException, Response  # type: ignore[import-not-found]
    from fastapi.responses import FileResponse  # type: ignore[import-not-found]

    @app.get("/workbench", include_in_schema=False)
    def page() -> Any:
        return FileResponse(ROOT / "app" / "static" / "workbench.html")

    @app.get("/api/workbench/status")
    def status() -> dict:
        return workbench.status()

    @app.post("/api/workbench/jobs", status_code=202)
    def start(payload: dict = Body(...)) -> dict:
        try:
            return workbench.start(payload)
        except BadRequest as exc:
            raise HTTPException(400, str(exc)) from None
        except Busy as exc:
            raise HTTPException(409, str(exc)) from None

    @app.get("/api/workbench/jobs/{job_id}")
    def job(job_id: str) -> dict:
        try:
            return workbench.job(job_id)
        except KeyError as exc:
            raise HTTPException(404, exc.args[0]) from None

    @app.get("/api/workbench/jobs/{job_id}/images/{rank}")
    def image(job_id: str, rank: int) -> Any:
        try:
            content = workbench.evidence_image(job_id, rank)
        except KeyError as exc:
            raise HTTPException(404, exc.args[0]) from None
        except M1Error as exc:
            raise HTTPException(503, str(exc)) from None
        return Response(content, media_type="image/png")
