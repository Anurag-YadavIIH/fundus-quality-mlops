"""The web service: one photo in, one grade out.

It logs a request ID, the status, the grade, the time, the model version and the numbers
used to notice drift. It never logs the photo or its file name.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Literal

import cv2
from fastapi import FastAPI, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from fundusq.drift import SIGNALS
from fundusq.grader import MAX_BYTES, Grader, RefusedError, load_watch
from fundusq.meters import Meters

FORM_ROOM = 10_000  # bytes that the upload form adds around the photo
PATHS = ("/grade", "/health", "/metrics")
AT_ONCE = 2  # photos opened at the same time. A large one needs over 100 MB.

log = logging.getLogger("fundusq")


class Answer(BaseModel):
    grade: Literal["Good", "Usable", "Reject"]
    probabilities: dict[str, float]
    model_version: str
    request_id: str


class Health(BaseModel):
    status: Literal["ok"]
    model_version: str


def create_app(folder: Path | None = None) -> FastAPI:
    """Start with a model folder. A missing or changed model stops the start."""
    threads = int(os.environ.get("FUNDUSQ_THREADS", "2"))
    cv2.setNumThreads(threads)
    folder = folder or Path(os.environ["FUNDUSQ_MODEL"])
    grader, watch = Grader(folder, threads), load_watch(folder)
    version = grader.about.version
    places, one_at_a_time = BoundedSemaphore(AT_ONCE), Lock()
    meters = Meters(version, watch is not None)
    _log_to_screen()
    app = FastAPI(title="fundusq", description="Research only. Not a medical device.")

    @app.middleware("http")
    async def follow(
        request: Request, answer: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        request.state.id, request.state.graded = str(uuid.uuid4()), None
        try:
            response = _too_large(request) or await answer(request)
        except Exception as error:
            # The kind of error only. Its text could hold something from the request.
            log.error(json.dumps({"request_id": request.state.id, "error": type(error).__name__}))
            response = _refuse(request, 500, "something went wrong")
        response.headers["X-Request-ID"] = request.state.id
        seconds, graded = time.perf_counter() - start, request.state.graded
        path = request.url.path if request.url.path in PATHS else "other"
        if path == "/grade":
            meters.request(response.status_code, seconds)
        seen = {
            "request_id": request.state.id,
            "path": path,
            "status": response.status_code,
            "grade": graded.grade if graded else None,
            "milliseconds": round(seconds * 1000, 1),
            "model_version": version,
        }
        if graded:
            numbers = zip(SIGNALS, graded.signals.tolist(), strict=True)
            seen["signals"] = {name: round(v, 4) for name, v in numbers if name != "grade"}
        log.info(json.dumps(seen))
        return response

    @app.exception_handler(RefusedError)
    def refused(request: Request, error: RefusedError) -> JSONResponse:
        return _refuse(request, error.status, error.reason)

    @app.get("/health")
    def health() -> Health:
        return Health(status="ok", model_version=version)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(meters.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/grade")
    def grade(request: Request, photo: UploadFile) -> Answer:
        with places:
            graded = grader.grade(photo.file.read())
        request.state.graded = graded
        meters.grade(graded.grade)
        if watch:
            with one_at_a_time:
                if judged := watch.add(graded.signals):
                    meters.judged(judged)
        return Answer.model_validate(
            {
                "grade": graded.grade,
                "probabilities": graded.probabilities,
                "model_version": version,
                "request_id": request.state.id,
            }
        )

    return app


def _too_large(request: Request) -> Response | None:
    """Stop a large upload before it is read."""
    if request.method != "POST":
        return None
    length = request.headers.get("content-length", "")
    if not length.isdigit():
        return _refuse(request, 411, "the request must state its length")
    if int(length) > MAX_BYTES + FORM_ROOM:
        return _refuse(request, 413, f"the file is over {MAX_BYTES // 1_000_000} MB")
    return None


def _refuse(request: Request, status: int, reason: str) -> JSONResponse:
    return JSONResponse({"detail": reason, "request_id": request.state.id}, status)


def _log_to_screen() -> None:
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
