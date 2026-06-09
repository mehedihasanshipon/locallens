"""Module B — Location Resolver tests.

Mix of pure unit tests (classify, bbox math) and live network tests (Nominatim).
"""
from __future__ import annotations

import pytest

from app.agents.location_resolver import _bbox_around, _classify, resolve


# ---------- Pure unit tests ----------

@pytest.mark.parametrize("inp,expected_q,expected_cc", [
    ("10001", "10001", "us"),
    ("10001-1234", "10001", "us"),
    ("SW1A 1AA", "SW1A 1AA", "gb"),
    ("sw1a 1aa", "SW1A 1AA", "gb"),
    ("M5V 3M8", "M5V 3M8", "ca"),
    ("Irvine CA", "Irvine CA", None),
    ("downtown Austin", "downtown Austin", None),
    ("Silicon Valley", "Silicon Valley", None),
])
def test_classify(inp, expected_q, expected_cc):
    q, cc = _classify(inp)
    assert q == expected_q
    assert cc == expected_cc


def test_bbox_around_centered():
    lat, lng = 30.0, -97.0
    s, w, n, e = _bbox_around(lat, lng, 5.0)
    # Center should be exact midpoint.
    assert abs((s + n) / 2 - lat) < 1e-9
    assert abs((w + e) / 2 - lng) < 1e-9
    # Width ≈ 2 * 5 km / 111 km/deg
    assert abs((n - s) - (10.0 / 111.0)) < 1e-9


def test_bbox_radius_scales():
    small = _bbox_around(0, 0, 1.0)
    big = _bbox_around(0, 0, 10.0)
    assert (big[2] - big[0]) == pytest.approx(10 * (small[2] - small[0]))


# ---------- Live network tests ----------

@pytest.mark.parametrize("loc,expect_label_substr", [
    ("Irvine CA", "Irvine"),
    ("10001", "New York"),
    ("downtown Austin", "Austin"),
    ("Silicon Valley", "Valley"),
    ("SW1A 1AA", "London"),
    ("M5V 3M8", "Toronto"),
])
def test_resolve_named_returns_correct_region(loc, expect_label_substr):
    geo = resolve(loc, radius_km=5.0)
    assert expect_label_substr.lower() in geo.label.lower(), \
        f"{loc!r} → {geo.label!r}"


def test_resolve_near_me_uses_ip():
    geo = resolve("near_me", radius_km=5.0)
    assert geo.lat != 0.0
    assert geo.lng != 0.0
    assert geo.label  # non-empty


def test_resolve_caches():
    """Second call should be served from disk cache (no exception, identical result)."""
    a = resolve("Austin", radius_km=5.0)
    b = resolve("Austin", radius_km=5.0)
    assert a.lat == b.lat and a.lng == b.lng and a.label == b.label


def test_resolve_radius_changes_bbox():
    a = resolve("Austin", radius_km=2.0)
    b = resolve("Austin", radius_km=20.0)
    width_a = a.bbox[2] - a.bbox[0]
    width_b = b.bbox[2] - b.bbox[0]
    assert width_b > width_a * 5  # 20km bbox is much wider than 2km


def test_resolve_unknown_raises():
    with pytest.raises(RuntimeError, match="nothing"):
        resolve("zzzqqq999nonexistentplace123abc", radius_km=5.0)
