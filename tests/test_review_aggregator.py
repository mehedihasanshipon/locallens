"""Module D — Review Aggregator pure-function tests.

Live tests (DDG + sentiment) live in test_pipeline_eval.py. This file covers the
deterministic helpers without hitting the network.
"""
from __future__ import annotations

import pytest

from app.agents.review_aggregator import (
    _estimate_rating_from_sentiment,
    _location_hint,
    _pull_review_snippets,
)
from app.schemas import BusinessListing


def test_estimate_rating_returns_none_for_no_snippets():
    assert _estimate_rating_from_sentiment(0.8, 0) is None


def test_estimate_rating_scales_with_sentiment():
    low = _estimate_rating_from_sentiment(0.1, 3)
    high = _estimate_rating_from_sentiment(0.9, 3)
    assert low is not None and high is not None
    assert low < high
    assert 1.0 <= low <= 5.0
    assert 1.0 <= high <= 5.0


def test_estimate_rating_endpoints():
    assert _estimate_rating_from_sentiment(0.0, 3) == 1.0
    assert _estimate_rating_from_sentiment(1.0, 3) == 5.0
    assert _estimate_rating_from_sentiment(0.5, 3) == 3.0


def test_location_hint_prefers_city():
    b = BusinessListing(name="X", raw_tags={"addr:city": "Austin", "addr:state": "TX"})
    assert _location_hint(b) == "Austin"


def test_location_hint_falls_back_to_state():
    b = BusinessListing(name="X", raw_tags={"addr:state": "TX"})
    assert _location_hint(b) == "TX"


def test_location_hint_empty_when_no_address():
    b = BusinessListing(name="X")
    assert _location_hint(b) == ""


def test_pull_review_snippets_cached_returns_list(tmp_path, monkeypatch):
    """Even when DDG is mocked off, cache hit returns the cached list directly."""
    from app.cache import get_cache
    cache = get_cache()
    cache.clear()
    fake_snippets = ["cached snippet 1", "cached snippet 2"]
    cache.set("reviews:acme:austin:3", fake_snippets, expire=60)
    out = _pull_review_snippets("Acme", "Austin", 3)
    assert out == fake_snippets
