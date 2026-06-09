"""Module D — Review Aggregator.

Real implementation (Week 4). Drops stubbed data from Week 1.

Strategy:
1. For each BusinessListing, build a query "<name> <city> reviews".
2. Pull top N DDG text snippets — these are the "review-ish" excerpts publicly available.
3. (Optional) Use Playwright to fetch top result for richer text. Skipped by default
   for latency; flip `review.use_playwright: true` in config to enable.
4. Run sentiment over collected snippets via sentiment.score_texts().
5. Estimate rating from sentiment when OSM has no stars tag.
6. Flag low_confidence when < 5 snippets or no rating.

Caching: per-business snippet pulls cached on diskcache to avoid repeat DDG calls.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

from app.agents.extract import extract_rating, extract_review_count
from app.agents.sentiment import aggregate_score
from app.cache import get_cache
from app.config import get_config
from app.schemas import BusinessListing

log = logging.getLogger(__name__)

_LOW_CONFIDENCE_THRESHOLD = 5


def _pull_review_snippets(name: str, location_hint: str, max_results: int) -> list[str]:
    """Fetch review-flavored text via DDG search snippets. Cached per (name, location)."""
    cache = get_cache()
    key = f"reviews:{name.lower()}:{location_hint.lower()}:{max_results}"
    if (hit := cache.get(key)) is not None:
        return hit  # type: ignore[no-any-return]

    snippets: list[str] = []
    try:
        from ddgs import DDGS
        query = f"{name} {location_hint} reviews"
        with DDGS() as ddgs:
            for hit in ddgs.text(query, max_results=max_results * 2):
                body = (hit.get("body") or "").strip()
                if body and len(body) > 30:
                    snippets.append(body)
                if len(snippets) >= max_results:
                    break
    except ImportError:
        log.warning("ddgs not installed, no snippets fetched")
    except Exception as e:
        log.warning("DDG review snippet pull failed for %r: %s", name, e)

    cache.set(key, snippets, expire=get_config()["cache"]["ttl_seconds"])
    return snippets


def _maybe_fetch_with_playwright(url: str) -> str:
    """Optional deep scrape. Off by default. Enable with config review.use_playwright=true."""
    try:
        from playwright.sync_api import sync_playwright
        from bs4 import BeautifulSoup
    except ImportError:
        return ""

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(url, timeout=15_000, wait_until="domcontentloaded")
            html = page.content()
            browser.close()
        soup = BeautifulSoup(html, "html.parser")
        # Strip scripts/styles, get visible text.
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        text = " ".join(soup.stripped_strings)
        return text[:3000]
    except Exception as e:
        log.warning("playwright fetch failed for %s: %s", url, e)
        return ""


def _estimate_rating_from_sentiment(sentiment: float, snippet_count: int) -> float | None:
    """Rough rating proxy when OSM has no stars. 1.0 sentiment → 5.0 stars, 0.0 → 1.0 stars."""
    if snippet_count == 0:
        return None
    return round(1.0 + sentiment * 4.0, 1)


def _location_hint(listing: BusinessListing) -> str:
    """Best-effort city/region label from raw tags for searching."""
    t = listing.raw_tags or {}
    return (t.get("addr:city") or t.get("addr:state") or "").strip()


def _enrich_one(listing: BusinessListing, max_snippets: int) -> BusinessListing:
    hint = _location_hint(listing)
    snippets = _pull_review_snippets(listing.name, hint, max_snippets)

    sentiment_score = aggregate_score(snippets) if snippets else None

    # Rating priority: 1) OSM stars tag, 2) regex-extracted from snippets, 3) sentiment-derived.
    osm_stars = listing.raw_tags.get("stars") if listing.raw_tags else None
    rating: float | None = None
    if osm_stars:
        try:
            rating = float(osm_stars)
        except (TypeError, ValueError):
            rating = None
    if rating is None:
        rating = extract_rating(snippets)
    if rating is None:
        rating = _estimate_rating_from_sentiment(sentiment_score or 0.5, len(snippets))

    # Review count: prefer extracted from snippet text (e.g., "(348 reviews)"); fall back to snippet count.
    extracted_count = extract_review_count(snippets)
    review_count = extracted_count if extracted_count is not None else len(snippets)

    return listing.model_copy(update={
        "rating": rating,
        "review_count": review_count,
        "review_texts": snippets[:max_snippets],
        "sentiment_score": sentiment_score,
        "low_confidence": len(snippets) < _LOW_CONFIDENCE_THRESHOLD or rating is None,
    })


def aggregate(listings: Iterable[BusinessListing]) -> list[BusinessListing]:
    """Parallel enrichment — DDG + sentiment fan out across threads.
    Each business is independent so threading is safe; Groq client is thread-safe."""
    cfg = get_config().get("sentiment", {})
    max_snippets = int(cfg.get("max_reviews_per_business", 6))
    items = list(listings)
    if not items:
        return []
    # Cap concurrency to stay within Groq free tier TPM budget.
    with ThreadPoolExecutor(max_workers=min(3, len(items))) as pool:
        return list(pool.map(lambda l: _enrich_one(l, max_snippets), items))


if __name__ == "__main__":
    from app.agents.location_resolver import resolve
    from app.agents.search_agent import search

    geo = resolve("Irvine CA")
    raw = search(geo, "sushi", 3)
    enriched = aggregate(raw[:3])
    for e in enriched:
        flag = " [LOW-CONF]" if e.low_confidence else ""
        sent = f"{e.sentiment_score:.2f}" if e.sentiment_score is not None else "n/a"
        print(f"{e.name}{flag}: rating={e.rating}  n={e.review_count}  sent={sent}")
        for snip in e.review_texts[:2]:
            print(f"   • {snip[:120]}...")
