"""The FastAPI application: JSON API under /api and the five pages.

Privacy: the text a visitor enters is analysed in memory and never written to disk or to the log.
Safety: see safe_fetch.py (links), the rate limits below, and the security headers set on every response.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fnd.config import load_config
from fnd.web import analysis, safe_fetch
from fnd.web.results import build_results

STATIC = Path(__file__).parent / "static"
PAGES = {"/": "index.html", "/detector": "detector.html", "/results": "results.html", "/how-it-works": "how-it-works.html", "/about": "about.html"}
MAX_BODY_BYTES = 100_000
LIMITS = {"/api/analyze": 60, "/api/analyze-url": 12}          # requests per minute per visitor
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


class TextRequest(BaseModel):
    """Body of /api/analyze."""

    text: str = Field(max_length=100_000)


class UrlRequest(BaseModel):
    """Body of /api/analyze-url."""

    url: str = Field(max_length=5_000)


class RateLimiter:
    """At most `limit` requests per `window` seconds for each key (sliding window, in memory)."""

    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit, self.window, self.clock = limit, window, clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """None if the request is allowed (and counted); otherwise the seconds to wait."""
        now = self.clock()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return self.window - (now - hits[0])
            hits.append(now)
            if len(self._hits) > 10_000:                                   # keep memory bounded
                for stale in [k for k, h in self._hits.items() if not h or now - h[-1] >= self.window]:
                    del self._hits[stale]
            return None


def error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    """The one error format of the API."""
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


def create_app(detector: Any | None = None, index: Any | None = None, fetcher: Callable[[str], safe_fetch.FetchedPage] | None = None,
               limits: dict[str, int] | None = None, results_provider: Callable[[], dict[str, Any]] | None = None) -> FastAPI:
    """Build the app. Without arguments it loads the real model and search index when it starts.

    The arguments let tests supply stand-ins for the model, the search index, the link fetcher and the results.
    """
    model_lock = threading.Lock()
    limiters = {path: RateLimiter(n) for path, n in (limits or LIMITS).items()}
    fetch = fetcher or safe_fetch.read_page
    results = results_provider or build_results

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.detector, app.state.index, app.state.model_error = detector, index, ""
        if detector is None:
            try:
                from fnd.predict import Detector

                app.state.detector = Detector()
            except FileNotFoundError as exc:
                app.state.model_error = str(exc)
        if index is None:
            try:
                from fnd.retrieval import FactCheckIndex

                app.state.index = FactCheckIndex.load()
            except FileNotFoundError:
                app.state.index = None
        yield

    app = FastAPI(title="Fake News and Misinformation Detector", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/"):
            if int(request.headers.get("content-length") or 0) > MAX_BODY_BYTES:
                return add_headers(error(413, "too_large", "The request is too large."), path)
            limiter = limiters.get(path)
            if limiter is not None:
                wait = limiter.check(request.client.host if request.client else "unknown")
                if wait is not None:
                    return add_headers(error(429, "rate_limited", "Too many requests. Please wait a moment and try again.", {"Retry-After": str(int(wait) + 1)}), path)
        return add_headers(await call_next(request), path)

    def add_headers(response, path: str):
        for name, value in SECURITY_HEADERS.items():
            response.headers[name] = value
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError):
        return error(422, "invalid_request", "The request was not understood. Please send the text or link as a short string.")

    def ready(app_: FastAPI) -> JSONResponse | None:
        if app_.state.detector is None:
            return error(503, "model_unavailable", "The model is not available on this server yet.")
        return None

    def run_analysis(text: str) -> dict[str, Any]:
        with model_lock:
            tau = getattr(app.state.detector, "tau", load_config()["app"]["tau"])
            return analysis.analyse(app.state.detector, app.state.index, text, tau)

    @app.post("/api/analyze")
    def analyze(body: TextRequest, request: Request):
        if (problem := ready(request.app)) is not None:
            return problem
        try:
            return run_analysis(body.text)
        except ValueError:
            return error(413, "text_too_long", f"The text is longer than {analysis.MAX_CHARS} characters. Please paste a shorter piece.")

    @app.post("/api/analyze-url")
    def analyze_url(body: UrlRequest, request: Request):
        if (problem := ready(request.app)) is not None:
            return problem
        try:
            page = fetch(body.url)
        except safe_fetch.UnsafeURL as exc:
            return error(400, "unsafe_url", str(exc))
        except safe_fetch.FetchError as exc:
            return error(502, "fetch_failed", str(exc))
        text, which = analysis.page_text_to_analyse(page.title, page.text)
        result = run_analysis(text)
        result["source"] = {"url": page.final_url, "host": page.host, "title": page.title, "analysed": which}
        return result

    @app.get("/api/health")
    def health(request: Request):
        det = request.app.state.detector
        return {"status": "ok" if det is not None else "degraded", "model_ready": det is not None, "search_ready": request.app.state.index is not None,
                "model_run": load_config()["app"]["run"], "tau": load_config()["app"]["tau"], "message": request.app.state.model_error}

    @app.get("/api/results")
    def get_results():
        return results()

    def page_handler(filename: str):
        def handler() -> FileResponse:
            return FileResponse(STATIC / filename, media_type="text/html; charset=utf-8")
        return handler

    for route, filename in PAGES.items():
        app.add_api_route(route, page_handler(filename), methods=["GET"], include_in_schema=False)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
