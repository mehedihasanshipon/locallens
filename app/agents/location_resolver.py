"""Module B — Location Resolver.

Turn 'near_me' / city / zip / neighborhood / landmark into lat/lng + bbox.

Week 3 hardening:
- Zip-code detection with country-code hint to Nominatim
- Retry on transient HTTP failures
- Clearer error messages
"""
from __future__ import annotations

import logging
import re
import time

import httpx

from app.cache import get_cache
from app.config import get_config
from app.schemas import GeoLocation

log = logging.getLogger(__name__)

KM_PER_DEG = 111.0

# Heuristic zip / postal patterns. Lightweight; not a full international postal regex.
_US_ZIP_RE = re.compile(r"^\s*(\d{5})(?:-\d{4})?\s*$")
_UK_POSTCODE_RE = re.compile(r"^\s*([A-Z]{1,2}\d{1,2}[A-Z]?\s*\d[A-Z]{2})\s*$", re.IGNORECASE)
_CA_POSTAL_RE = re.compile(r"^\s*([A-Z]\d[A-Z]\s*\d[A-Z]\d)\s*$", re.IGNORECASE)

_NEAR_ME_TOKENS = {"near_me", "near me", "me", "around me", "by me",
                   "close to me", "my area", "my location", ""}

_NOMINATIM_RETRIES = 3
_RETRY_BACKOFF = 0.6


def _bbox_around(lat: float, lng: float, radius_km: float) -> tuple[float, float, float, float]:
    d = radius_km / KM_PER_DEG
    return (lat - d, lng - d, lat + d, lng + d)


def _classify(location: str) -> tuple[str, str | None]:
    """Return (cleaned_query, country_code_hint)."""
    s = location.strip()
    if m := _US_ZIP_RE.match(s):
        return m.group(1), "us"
    if m := _UK_POSTCODE_RE.match(s):
        return m.group(1).upper(), "gb"
    if m := _CA_POSTAL_RE.match(s):
        return m.group(1).upper(), "ca"
    return s, None


def _resolve_near_me(user_ip: str | None) -> GeoLocation:
    cfg = get_config()["ip_geo"]
    url = cfg["url"] + (user_ip or "")
    r = httpx.get(url, timeout=10.0)
    r.raise_for_status()
    d = r.json()
    if d.get("status") != "success":
        raise RuntimeError(f"ip-api failed: {d}")
    lat, lng = d["lat"], d["lon"]
    return GeoLocation(
        lat=lat,
        lng=lng,
        bbox=_bbox_around(lat, lng, 5.0),
        label=f"{d.get('city','')}, {d.get('regionName','')}".strip(", "),
    )


def _nominatim_get(params: dict, headers: dict, url: str) -> list[dict]:
    last_err: Exception | None = None
    for attempt in range(1, _NOMINATIM_RETRIES + 1):
        try:
            r = httpx.get(url, params=params, headers=headers, timeout=15.0)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, httpx.RequestError) as e:
            last_err = e
            log.warning("nominatim attempt %d failed: %s", attempt, e)
            if attempt < _NOMINATIM_RETRIES:
                time.sleep(_RETRY_BACKOFF * attempt)
    raise RuntimeError(f"nominatim unreachable after {_NOMINATIM_RETRIES} attempts: {last_err}")


def _resolve_named(name: str) -> GeoLocation:
    cfg = get_config()["nominatim"]
    cleaned, country = _classify(name)
    params = {"q": cleaned, "format": "json", "limit": 1, "addressdetails": 1}
    if country:
        params["countrycodes"] = country
    headers = {"User-Agent": cfg["user_agent"], "Accept-Language": "en"}

    arr = _nominatim_get(params, headers, cfg["url"])

    # Retry without country hint if first pass was empty.
    if not arr and country:
        params.pop("countrycodes", None)
        arr = _nominatim_get(params, headers, cfg["url"])

    if not arr:
        raise RuntimeError(f"nominatim found nothing for {name!r}")

    top = arr[0]
    lat, lng = float(top["lat"]), float(top["lon"])
    s, n, w, e = (float(x) for x in top["boundingbox"])
    return GeoLocation(lat=lat, lng=lng, bbox=(s, w, n, e), label=top.get("display_name", name))


def resolve(location: str, radius_km: float = 5.0, user_ip: str | None = None) -> GeoLocation:
    cache = get_cache()
    key = f"loc:{location.lower()}:{radius_km}:{user_ip or ''}"
    if (hit := cache.get(key)) is not None:
        return GeoLocation.model_validate(hit)

    if location.lower().strip() in _NEAR_ME_TOKENS:
        geo = _resolve_near_me(user_ip)
    else:
        geo = _resolve_named(location)

    geo = geo.model_copy(update={"bbox": _bbox_around(geo.lat, geo.lng, radius_km)})
    cache.set(key, geo.model_dump(), expire=get_config()["cache"]["ttl_seconds"])
    return geo


if __name__ == "__main__":
    queries = [
        "near_me", "near me", "around me",
        "Irvine CA", "10001", "10001-1234",
        "downtown Austin", "Silicon Valley",
        "SW1A 1AA",  # Buckingham Palace UK postcode
        "M5V 3M8",   # Toronto CA postal
    ]
    for q in queries:
        try:
            g = resolve(q, radius_km=5.0)
            print(f"OK  {q!r:30} → {g.label[:60]}  ({g.lat:.4f}, {g.lng:.4f})")
        except Exception as e:
            print(f"ERR {q!r:30} → {e}")
