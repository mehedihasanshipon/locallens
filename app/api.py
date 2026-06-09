"""Module G — FastAPI service.

Endpoints:
  GET  /health              liveness
  GET  /metrics             cache stats + tracing status
  POST /search              sync end-to-end (one response)
  POST /search/stream       SSE — events per pipeline stage

Run: uv run uvicorn app.api:app --reload
"""
from __future__ import annotations

import json
import logging
from typing import Annotated, AsyncIterator

from fastapi import FastAPI, File, Header, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from app.agents import searxng
from app.cache import get_cache
from app.pipeline import run, run_stream
from app.schemas import SearchRequest, SearchResponse
from app.settings import UserSettings, get_for_session, put_for_session
from app.tracing import is_enabled as tracing_enabled

logging.basicConfig(
    level=logging.INFO,
    format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
)
log = logging.getLogger("locallens")

app = FastAPI(title="LocalLens", version="0.6.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173", "http://127.0.0.1:5173",  # Vite dev
        "http://localhost:3000",                            # alt React dev
        "http://localhost:8080", "http://127.0.0.1:8080",  # docker compose frontend
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


class MetricsResponse(BaseModel):
    cache_size: int
    cache_dir: str
    tracing_enabled: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    cache = get_cache()
    return MetricsResponse(
        cache_size=len(cache),
        cache_dir=str(cache.directory),
        tracing_enabled=tracing_enabled(),
    )


@app.get("/settings/{session_id}", response_model=UserSettings)
def get_settings(session_id: str) -> UserSettings:
    return get_for_session(session_id)


@app.put("/settings/{session_id}", response_model=UserSettings)
def put_settings(session_id: str, settings: UserSettings) -> UserSettings:
    put_for_session(session_id, settings)
    log.info("settings updated session=%s mode=%s provider=%s ranking=%s",
            session_id, settings.mode, settings.llm_provider, settings.ranking_enabled)
    return settings


@app.get("/searxng/health")
def searxng_health(url: str | None = None) -> dict:
    """Probe configured SearXNG instance. Useful for the settings UI to test custom URLs."""
    ok = searxng.health(url)
    return {"ok": ok, "url": url or "<config default>"}


class TranscribeResponse(BaseModel):
    text: str


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(audio: UploadFile = File(...)) -> TranscribeResponse:
    """Accept audio blob from browser MediaRecorder. Whisper-tiny transcribes locally."""
    from app.agents.transcribe import transcribe_audio_bytes
    data = await audio.read()
    log.info("transcribe %d bytes content_type=%s", len(data), audio.content_type)
    text = transcribe_audio_bytes(data, content_type=audio.content_type or "audio/webm")
    return TranscribeResponse(text=text)


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, x_forwarded_for: Annotated[str | None, Header()] = None) -> SearchResponse:
    ip = req.user_ip or (x_forwarded_for or "").split(",")[0].strip() or None
    settings = get_for_session(req.session_id) if req.session_id else UserSettings()
    log.info("search query=%r ip=%s session=%s mode=%s",
            req.query, ip, req.session_id, settings.mode)
    return run(req.query, user_ip=ip, session_id=req.session_id, settings=settings)


def _serialize(payload: object) -> str:
    """Pydantic models → JSON; lists of them → list of JSON; everything else → str."""
    if isinstance(payload, BaseModel):
        return payload.model_dump_json()
    if isinstance(payload, list):
        return json.dumps([p.model_dump() if isinstance(p, BaseModel) else p for p in payload])
    return json.dumps(payload, default=str)


async def _stream_pipeline(query: str, ip: str | None, session_id: str | None,
                          settings: UserSettings) -> AsyncIterator[dict]:
    import asyncio
    loop = asyncio.get_event_loop()

    def _next(it):
        try:
            return next(it)
        except StopIteration:
            return None

    it = run_stream(query, user_ip=ip, session_id=session_id, settings=settings)
    while True:
        item = await loop.run_in_executor(None, _next, it)
        if item is None:
            break
        event, payload = item
        yield {"event": event, "data": _serialize(payload)}


@app.post("/search/stream")
async def search_stream_post(
    req: SearchRequest,
    x_forwarded_for: Annotated[str | None, Header()] = None,
) -> EventSourceResponse:
    """SSE — POST variant for clients that can send a JSON body."""
    ip = req.user_ip or (x_forwarded_for or "").split(",")[0].strip() or None
    settings = get_for_session(req.session_id) if req.session_id else UserSettings()
    log.info("search/stream POST query=%r mode=%s session=%s", req.query, settings.mode, req.session_id)
    return EventSourceResponse(_stream_pipeline(req.query, ip, req.session_id, settings))


@app.get("/search/stream")
async def search_stream_get(
    q: str,
    session: str | None = None,
    mode: str | None = None,
    ranking: bool | None = None,
    provider: str | None = None,
    model: str | None = None,
    country: str | None = None,
    language: str | None = None,
    searxng_url: str | None = None,
    x_forwarded_for: Annotated[str | None, Header()] = None,
) -> EventSourceResponse:
    """SSE — GET variant for browsers using EventSource (no POST support).
    Query-string overrides win over stored session settings, so the frontend can
    pass current panel state without first PUTting settings."""
    ip = (x_forwarded_for or "").split(",")[0].strip() or None
    base = get_for_session(session) if session else UserSettings()
    overrides: dict = {}
    if mode in {"info", "discover", "auto"}:
        overrides["mode"] = mode
    if ranking is not None:
        overrides["ranking_enabled"] = ranking
    if provider in {"groq", "ollama"}:
        overrides["llm_provider"] = provider
    if model:
        overrides["llm_model"] = model
    if country:
        overrides["country"] = country
    if language:
        overrides["language"] = language
    if searxng_url:
        overrides["searxng_url"] = searxng_url
    settings = base.model_copy(update=overrides) if overrides else base
    log.info("search/stream GET q=%r mode=%s ranking=%s session=%s",
            q, settings.mode, settings.ranking_enabled, session)
    return EventSourceResponse(_stream_pipeline(q, ip, session, settings))
