"""Module C — Search Agent tests.

Pure unit tests for filter mapping, query building, dedup math, haversine.
Live tests for Overpass + DDG fallback.
"""
from __future__ import annotations

import pytest

from app.agents.location_resolver import resolve
from app.agents.search_agent import (
    _build_overpass_query,
    _dedup,
    _haversine_km,
    _normalize_name,
    _osm_filter_for,
    search,
)
from app.schemas import BusinessListing, GeoLocation


# ---------- Pure unit tests ----------

@pytest.mark.parametrize("category,expect_substr", [
    ("sushi restaurant", "sushi|japanese"),
    ("cafe", "cafe"),
    ("dentist", "dentist"),
    ("grocery store", "supermarket"),
    ("co-working", "coworking"),
])
def test_osm_filter_maps_category(category, expect_substr):
    assert expect_substr in _osm_filter_for(category)


def test_osm_filter_fallback_for_unknown_category():
    """Unmapped category should fall back to name regex."""
    f = _osm_filter_for("zebra-grooming-service")
    assert "name" in f and "zebra-grooming-service" in f


def test_build_overpass_query_includes_bbox():
    geo = GeoLocation(lat=30.0, lng=-97.0, bbox=(29.0, -98.0, 31.0, -96.0), label="x")
    q = _build_overpass_query(geo, "cafe", 3)
    assert "29.0" in q and "-98.0" in q and "31.0" in q and "-96.0" in q
    assert "out:json" in q
    assert "node" in q and "way" in q


def test_haversine_zero():
    a = BusinessListing(name="A", lat=30.0, lng=-97.0)
    b = BusinessListing(name="B", lat=30.0, lng=-97.0)
    assert _haversine_km(a, b) < 0.001


def test_haversine_known_distance():
    # Austin to Dallas is ~300 km.
    austin = BusinessListing(name="A", lat=30.27, lng=-97.74)
    dallas = BusinessListing(name="D", lat=32.78, lng=-96.80)
    d = _haversine_km(austin, dallas)
    assert 280 < d < 320


def test_haversine_missing_coords_returns_inf():
    a = BusinessListing(name="A", lat=None, lng=None)
    b = BusinessListing(name="B", lat=30.0, lng=-97.0)
    import math
    assert math.isinf(_haversine_km(a, b))


def test_dedup_merges_same_name_close():
    """Same-named entries within 50m collapse into one."""
    a = BusinessListing(name="Acme Sushi", lat=30.0, lng=-97.0, source="overpass")
    # 0.0001 deg ≈ 11m — well within 50m threshold
    b = BusinessListing(name="acme sushi", lat=30.0001, lng=-97.0001, source="duckduckgo")
    out = _dedup([a, b])
    assert len(out) == 1


def test_dedup_keeps_distinct_names():
    a = BusinessListing(name="Acme Sushi", lat=30.0, lng=-97.0)
    b = BusinessListing(name="Beta Sushi", lat=30.0, lng=-97.0)
    assert len(_dedup([a, b])) == 2


def test_dedup_keeps_same_name_far_apart():
    a = BusinessListing(name="Starbucks", lat=30.0, lng=-97.0)
    b = BusinessListing(name="Starbucks", lat=30.5, lng=-97.5)  # ~70 km away
    assert len(_dedup([a, b])) == 2


@pytest.mark.parametrize("a,b,expected", [
    ("Starbucks", "starbucks", True),
    ("Starbucks Coffee", "Starbucks", True),
    ("Joe's Coffee Shop", "joes coffee shop", True),
    ("Starbucks", "Peet's Coffee", False),
])
def test_normalize_name(a, b, expected):
    assert (_normalize_name(a) == _normalize_name(b)) == expected


def test_dedup_collapses_cross_source_normalized_name():
    """OSM returns 'Starbucks Coffee', DDG returns 'Starbucks' — same business."""
    osm = BusinessListing(name="Starbucks Coffee", lat=30.0, lng=-97.0, source="overpass")
    ddg = BusinessListing(name="Starbucks", lat=30.0005, lng=-97.0005, source="duckduckgo")
    assert len(_dedup([osm, ddg])) == 1


# ---------- Live network tests ----------

def test_search_overpass_returns_results():
    geo = resolve("Irvine CA", radius_km=5.0)
    results = search(geo, "sushi", 3)
    assert len(results) >= 3, f"got only {len(results)} sushi places in Irvine"
    assert all(r.source in ("overpass", "duckduckgo") for r in results)


def test_search_falls_back_when_overpass_empty():
    """Obscure category unlikely in OSM should trigger DDG fallback."""
    geo = resolve("Austin", radius_km=5.0)
    results = search(geo, "vegan ice cream shop", 3)
    sources = {r.source for r in results}
    assert "duckduckgo" in sources, f"expected DDG fallback, got sources={sources}"


def test_search_caches_results():
    geo = resolve("Irvine CA", radius_km=5.0)
    a = search(geo, "cafe", 3)
    b = search(geo, "cafe", 3)
    assert [(r.name, r.source) for r in a] == [(r.name, r.source) for r in b]
