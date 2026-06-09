"""SearXNG client.

SearXNG is a self-hosted metasearch engine that aggregates results from many
public engines (Google, Bing, DDG, Brave, Wikipedia, Reddit, etc.) and exposes
a JSON API. Free, no API key, fast.

This module is the new primary web-search backbone. Replaces / augments DDG in
both the search agent (local discovery) and the new info-mode pipeline.

Self-host via docker:
    docker run -p 8888:8080 -e BASE_URL=http://localhost:8888/ searxng/searxng:latest

Or use any public instance from https://searx.space/ — list periodically rotates.
Configure in app/config.yaml -> searxng.url. Settings overrides also accepted.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Literal

import httpx
from pydantic import BaseModel

from app.cache import get_cache
from app.config import get_config

log = logging.getLogger(__name__)


class SearxResult(BaseModel):
    """Normalized SearXNG hit. Same shape regardless of upstream engine."""
    title: str
    url: str
    content: str = ""             # snippet/preview
    engine: str = ""              # which underlying engine returned it (google, ddg, wiki, …)
    score: float = 0.0
    category: str = "general"     # general, news, images, videos, map, …


# SearXNG category strings — exposed as Literal for IDE/test help.
SearxCategory = Literal["general", "news", "videos", "images", "map", "science", "social_media"]


_DEFAULT_RETRIES = 3
_DEFAULT_BACKOFF = 1.0
_RATE_LIMIT_S = 0.25
_last_call: float = 0.0


def _rate_limit() -> None:
    global _last_call
    elapsed = time.perf_counter() - _last_call
    if elapsed < _RATE_LIMIT_S:
        time.sleep(_RATE_LIMIT_S - elapsed)
    _last_call = time.perf_counter()


def _resolve_urls(override: str | None) -> list[str]:
    """Return ordered list: override → env SEARXNG_URL → config → fallbacks."""
    cfg = get_config().get("searxng", {})
    env_url = os.getenv("SEARXNG_URL")
    primary = override or env_url or str(cfg.get("url", "http://localhost:8888"))
    fallbacks = [str(u) for u in cfg.get("fallback_urls", [])]
    seen: set[str] = set()
    ordered: list[str] = []
    for u in [primary, *fallbacks]:
        u = u.rstrip("/")
        if u and u not in seen:
            seen.add(u)
            ordered.append(u)
    return ordered


def _resolve_url(override: str | None) -> str:
    """Single-URL helper. First in the fallback chain."""
    urls = _resolve_urls(override)
    return urls[0] if urls else "http://localhost:8888"


def search(
    query: str,
    *,
    count: int = 10,
    language: str = "en",
    category: SearxCategory = "general",
    instance_url: str | None = None,
) -> list[SearxResult]:
    """Hit SearXNG /search?format=json. Returns top-N normalized results.

    Cached by (url, query, count, language, category). 24h TTL.
    Empty list on failure — never raises (callers can degrade gracefully).
    """
    if not query.strip():
        return []

    urls = _resolve_urls(instance_url)
    # Cache key uses the FIRST URL only — same query results are valid regardless
    # of which fallback served them.
    primary = urls[0] if urls else "http://localhost:8888"
    cache_key = f"searxng:{primary}:{query.lower()}:{count}:{language}:{category}"
    cache = get_cache()
    if (hit := cache.get(cache_key)) is not None:
        return [SearxResult.model_validate(x) for x in hit]

    params = {
        "q": query,
        "format": "json",
        "language": language,
        "categories": category,
        "safesearch": "1",
    }
    headers = {
        "User-Agent": "LocalLens/0.8 (https://github.com)",
        "Accept": "application/json",
    }

    last_err: Exception | None = None
    for url in urls:
        for attempt in range(1, _DEFAULT_RETRIES + 1):
            try:
                _rate_limit()
                r = httpx.get(f"{url}/search", params=params, headers=headers,
                             timeout=15.0, follow_redirects=True)
                if r.status_code == 429:
                    raise httpx.HTTPStatusError("429 rate limited", request=r.request, response=r)
                r.raise_for_status()
                # Some public instances disable JSON API and return HTML.
                if "application/json" not in r.headers.get("content-type", ""):
                    raise ValueError(f"non-json response from {url}")
                data = r.json()
                results = _parse(data, count)
                if results:
                    cache.set(cache_key, [x.model_dump() for x in results],
                             expire=get_config().get("cache", {}).get("ttl_seconds", 86400))
                    return results
                # Empty list — try next instance.
                break
            except (httpx.HTTPError, httpx.RequestError, ValueError) as e:
                last_err = e
                log.warning("searxng %s attempt %d/%d: %s", url, attempt, _DEFAULT_RETRIES, e)
                if attempt < _DEFAULT_RETRIES:
                    time.sleep(_DEFAULT_BACKOFF * attempt)
        # Try next URL after exhausting attempts on this one.

    log.error("searxng exhausted all instances: %s", last_err)
    return []


def _parse(data: dict, count: int) -> list[SearxResult]:
    out: list[SearxResult] = []
    for raw in (data.get("results", []) or [])[: count * 2]:
        if not raw.get("url"):
            continue
        out.append(SearxResult(
            title=str(raw.get("title", "")).strip()[:300],
            url=str(raw.get("url", "")).strip(),
            content=str(raw.get("content", "")).strip()[:2000],
            engine=str(raw.get("engine", "")),
            score=float(raw.get("score", 0.0) or 0.0),
            category=str(raw.get("category", "general")),
        ))
        if len(out) >= count:
            break
    return out


def health(instance_url: str | None = None) -> bool:
    """Quick health probe. Returns True if instance responds to /healthz or /."""
    url = _resolve_url(instance_url)
    for path in ("/healthz", "/"):
        try:
            r = httpx.get(f"{url}{path}", timeout=5.0)
            if r.status_code < 500:
                return True
        except httpx.RequestError:
            continue
    return False
