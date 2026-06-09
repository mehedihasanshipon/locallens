"""Module C — Search Agent.

Multi-source business search with fallback chain:
  Overpass (OSM)  →  DuckDuckGo text search

All sources normalize to BusinessListing. Playwright fallback lands Week 4 with
review scraping (same dependency).

Week 3 hardening:
- Retry on Overpass transient failures + per-instance rate limit
- DuckDuckGo fallback when Overpass returns thin results
- Source-aware dedup (name + lat/lng proximity for OSM duplicates)
"""
from __future__ import annotations

import logging
import math
import time

import httpx

from app.cache import get_cache
from app.config import get_config
from app.schemas import BusinessListing, GeoLocation

log = logging.getLogger(__name__)

_OVERPASS_RETRIES = 3
_OVERPASS_BACKOFF = 1.5
_OVERPASS_RATE_LIMIT_S = 0.5     # be polite — public instance
_last_overpass_call: float = 0.0


# ---------- Source 1: Overpass (OSM) ----------

def _osm_filter_for(category: str) -> str:
    cfg = get_config()["osm_category_map"]
    # Normalize "co-working" / "co working" / "coworking" → "coworking" before lookup.
    cat = category.lower().replace("-", "").replace(" ", "")
    for keyword, osm_filter in cfg.items():
        if keyword.replace("-", "").replace(" ", "") in cat:
            return osm_filter
    return f'["name"~"{category}",i]'


def _build_overpass_query(geo: GeoLocation, category: str, limit: int) -> str:
    s, w, n, e = geo.bbox
    osm_filter = _osm_filter_for(category)
    return f"""
[out:json][timeout:25];
(
  node{osm_filter}({s},{w},{n},{e});
  way{osm_filter}({s},{w},{n},{e});
);
out center {limit * 3};
""".strip()


def _rate_limit_overpass() -> None:
    global _last_overpass_call
    elapsed = time.perf_counter() - _last_overpass_call
    if elapsed < _OVERPASS_RATE_LIMIT_S:
        time.sleep(_OVERPASS_RATE_LIMIT_S - elapsed)
    _last_overpass_call = time.perf_counter()


def _overpass_post(query: str) -> dict:
    cfg = get_config()["overpass"]
    headers = {"User-Agent": "LocalLens/0.1", "Accept": "application/json"}
    last_err: Exception | None = None
    for attempt in range(1, _OVERPASS_RETRIES + 1):
        try:
            _rate_limit_overpass()
            r = httpx.post(cfg["url"], data={"data": query},
                          headers=headers, timeout=cfg["timeout_seconds"])
            if r.status_code == 429:
                raise httpx.HTTPStatusError("429 rate limited", request=r.request, response=r)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, httpx.RequestError) as e:
            last_err = e
            log.warning("overpass attempt %d failed: %s", attempt, e)
            if attempt < _OVERPASS_RETRIES:
                time.sleep(_OVERPASS_BACKOFF * attempt)
    raise RuntimeError(f"overpass failed after {_OVERPASS_RETRIES}: {last_err}")


def _overpass_to_listings(data: dict, count: int) -> list[BusinessListing]:
    listings: list[BusinessListing] = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        name = tags.get("name")
        if not name:
            continue
        lat = el.get("lat") or el.get("center", {}).get("lat")
        lng = el.get("lon") or el.get("center", {}).get("lon")
        address_parts = [
            tags.get("addr:housenumber"),
            tags.get("addr:street"),
            tags.get("addr:city"),
        ]
        listings.append(
            BusinessListing(
                name=name,
                address=" ".join(p for p in address_parts if p),
                lat=lat,
                lng=lng,
                source="overpass",
                raw_tags=tags,
                hours=tags.get("opening_hours"),
            )
        )
        if len(listings) >= count * 3:
            break
    return listings


def _search_overpass(geo: GeoLocation, category: str, count: int) -> list[BusinessListing]:
    query = _build_overpass_query(geo, category, count)
    data = _overpass_post(query)
    return _overpass_to_listings(data, count)


# ---------- Source 2: DuckDuckGo text search ----------

def _search_duckduckgo(geo: GeoLocation, category: str, count: int) -> list[BusinessListing]:
    """Fallback when OSM is thin. Returns name-only listings; coords filled from geo center."""
    try:
        from ddgs import DDGS
    except ImportError:
        log.warning("ddgs not installed, skipping DDG fallback")
        return []

    location_hint = geo.label or f"{geo.lat:.3f},{geo.lng:.3f}"
    query = f"{category} in {location_hint}"
    out: list[BusinessListing] = []
    try:
        with DDGS() as ddgs:
            for hit in ddgs.text(query, max_results=count * 3):
                title = hit.get("title", "").strip()
                if not title:
                    continue
                # Strip trailing site name (e.g. "Acme Sushi - Yelp" → "Acme Sushi")
                name = title.split(" - ")[0].split(" | ")[0].strip()
                out.append(BusinessListing(
                    name=name,
                    address="",
                    lat=geo.lat,
                    lng=geo.lng,
                    source="duckduckgo",
                    raw_tags={"url": hit.get("href", ""), "snippet": hit.get("body", "")},
                ))
                if len(out) >= count * 2:
                    break
    except Exception as e:
        log.warning("DDG search failed: %s", e)
    return out


# ---------- Dedup + orchestration ----------

def _haversine_km(a: BusinessListing, b: BusinessListing) -> float:
    if None in (a.lat, a.lng, b.lat, b.lng):
        return math.inf
    lat1, lng1, lat2, lng2 = map(math.radians, (a.lat, a.lng, b.lat, b.lng))
    dlat, dlng = lat2 - lat1, lng2 - lng1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


_PUNCT_RE = __import__("re").compile(r"[^\w\s]")
_WS_RE = __import__("re").compile(r"\s+")
_CHAIN_SUFFIX_RE = __import__("re").compile(
    r"\s*(restaurant|cafe|bar|inc|llc|co|company|coffee|store|shop|pizza)\.?\s*$",
    __import__("re").IGNORECASE,
)


def _normalize_name(name: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace, drop trailing generic word.
    'Starbucks Coffee' and 'Starbucks' both normalize to 'starbucks'.
    "Joe's Coffee" → "joes coffee" (apostrophes drop with no space)."""
    s = name.lower()
    s = s.replace("'", "").replace("’", "")  # apostrophes drop, no space
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    s = _CHAIN_SUFFIX_RE.sub("", s).strip()
    return s


def _dedup(listings: list[BusinessListing]) -> list[BusinessListing]:
    """Merge cross-source duplicates by normalized name + coord proximity.

    Two listings collapse when:
      - Normalized names match AND coords within 100m (same business, different sources), OR
      - Exact name match AND coords within 200m (chain instance at same site).
    """
    out: list[BusinessListing] = []
    for l in listings:
        n_l = _normalize_name(l.name)
        merged = False
        for existing in out:
            n_e = _normalize_name(existing.name)
            dist = _haversine_km(existing, l)
            if n_e == n_l and dist < 0.1:
                merged = True
                break
            if existing.name.lower() == l.name.lower() and dist < 0.2:
                merged = True
                break
        if not merged:
            out.append(l)
    return out


def search(geo: GeoLocation, category: str, count: int) -> list[BusinessListing]:
    cache = get_cache()
    key = f"search:{category.lower()}:{geo.lat:.4f}:{geo.lng:.4f}:{count}"
    if (hit := cache.get(key)) is not None:
        return [BusinessListing.model_validate(x) for x in hit]

    listings = _search_overpass(geo, category, count)
    if len(listings) < count:
        log.info("overpass returned %d, falling back to DDG", len(listings))
        listings.extend(_search_duckduckgo(geo, category, count))

    listings = _dedup(listings)[: count * 3]
    cache.set(key, [l.model_dump() for l in listings],
              expire=get_config()["cache"]["ttl_seconds"])
    return listings


if __name__ == "__main__":
    from app.agents.location_resolver import resolve

    geo = resolve("Irvine CA", radius_km=5.0)
    results = search(geo, "sushi", 3)
    print(f"\n{len(results)} results for sushi near Irvine:")
    for r in results:
        print(f"  [{r.source}] {r.name} | {r.address}")

    # Trigger DDG fallback — obscure category unlikely in OSM
    geo2 = resolve("Austin", radius_km=5.0)
    results2 = search(geo2, "vegan ice cream shop", 3)
    print(f"\n{len(results2)} results for vegan ice cream near Austin:")
    for r in results2:
        print(f"  [{r.source}] {r.name}")
