"""Module E — Scorer tests. Pure unit tests, no network."""
from __future__ import annotations

import pytest

from app.agents.scorer import (
    _norm_rating,
    _norm_review_count,
    _norm_sentiment,
    _weights_for,
    rank,
    score_one,
)
from app.schemas import BusinessListing, Intent


def _intent(filters=None, count=3) -> Intent:
    return Intent(
        category="cafe",
        count=count,
        location="near_me",
        radius_km=5.0,
        sort_by="rating",
        filters=filters or [],
    )


def _biz(name, rating=None, review_count=0, sentiment=None) -> BusinessListing:
    return BusinessListing(
        name=name,
        rating=rating,
        review_count=review_count,
        sentiment_score=sentiment,
    )


# ---------- Normalization functions ----------

@pytest.mark.parametrize("rating,expected", [
    (None, 0.0),
    (0.0, 0.0),
    (2.5, 50.0),
    (5.0, 100.0),
    (6.0, 100.0),  # clamped
])
def test_norm_rating(rating, expected):
    assert _norm_rating(rating) == pytest.approx(expected)


@pytest.mark.parametrize("count,bounds", [
    (0, (0, 0)),
    (1, (10, 30)),       # ~30
    (50, (60, 75)),      # ~70
    (500, (95, 100)),    # ~100
    (10_000, (100, 100)),  # clamped
])
def test_norm_review_count_monotonic(count, bounds):
    score = _norm_review_count(count)
    lo, hi = bounds
    assert lo <= score <= hi, f"count={count}, got {score}"


def test_norm_review_count_increases():
    """More reviews always score higher (within int range)."""
    assert _norm_review_count(10) < _norm_review_count(100) < _norm_review_count(500)


@pytest.mark.parametrize("s,expected", [
    (None, 0.0),
    (0.0, 0.0),
    (0.5, 50.0),
    (1.0, 100.0),
])
def test_norm_sentiment(s, expected):
    assert _norm_sentiment(s) == pytest.approx(expected)


# ---------- Weight selection ----------

def test_weights_default_no_filters():
    w = _weights_for(_intent(filters=[]))
    # Default weights should sum to 1.0
    assert sum(w.values()) == pytest.approx(1.0)


def test_weights_affordable_override_fires():
    base = _weights_for(_intent(filters=[]))
    overridden = _weights_for(_intent(filters=["affordable"]))
    # Affordable should boost review_count.
    assert overridden["review_count"] > base["review_count"]


def test_weights_unrelated_filter_no_change():
    base = _weights_for(_intent(filters=[]))
    same = _weights_for(_intent(filters=["open_now"]))  # no override defined
    assert base == same


# ---------- Composite score + ranking ----------

def test_perfect_business_scores_near_100():
    b = _biz("ideal", rating=5.0, review_count=500, sentiment=1.0)
    s = score_one(b, _intent())
    assert s > 90


def test_terrible_business_scores_low():
    b = _biz("awful", rating=1.0, review_count=1, sentiment=0.05)
    s = score_one(b, _intent())
    assert s < 50


def test_missing_data_does_not_crash():
    b = _biz("no data")
    s = score_one(b, _intent())
    assert 0 <= s <= 100


def test_rank_orders_by_score():
    intent = _intent(count=3)
    listings = [
        _biz("low", rating=2.0, review_count=10, sentiment=0.3),
        _biz("high", rating=4.8, review_count=200, sentiment=0.9),
        _biz("mid", rating=3.5, review_count=50, sentiment=0.6),
    ]
    out = rank(listings, intent)
    assert [l.name for l in out] == ["high", "mid", "low"]


def test_rank_respects_count():
    intent = _intent(count=2)
    listings = [_biz(f"b{i}", rating=4.0, review_count=10, sentiment=0.7) for i in range(5)]
    out = rank(listings, intent)
    assert len(out) == 2


def test_rank_writes_composite_score():
    out = rank([_biz("a", rating=4.0, review_count=10, sentiment=0.7)], _intent())
    assert out[0].composite_score > 0


def test_affordable_filter_changes_score():
    """Affordable shifts weights toward review_count; same business gets a different score."""
    b = _biz("any", rating=4.0, review_count=200, sentiment=0.7)
    s_default = score_one(b, _intent(filters=[]))
    s_affordable = score_one(b, _intent(filters=["affordable"]))
    assert s_default != s_affordable, \
        f"override didn't change score: {s_default} == {s_affordable}"


def test_semantic_signal_ignored_when_no_tag():
    """If raw_tags has no _semantic_score, signal contributes 0 (no crash)."""
    b = _biz("no semantic", rating=4.0, review_count=10, sentiment=0.5)
    s = score_one(b, _intent())
    assert s > 0


def test_semantic_signal_read_from_raw_tags():
    """_semantic_score in raw_tags is parsed by _norm_semantic."""
    from app.agents.scorer import _norm_semantic
    b = _biz("with semantic")
    b = b.model_copy(update={"raw_tags": {"_semantic_score": "0.85"}})
    assert _norm_semantic(b) == pytest.approx(85.0)


def test_semantic_signal_bad_value_returns_zero():
    """Malformed _semantic_score doesn't crash; returns 0."""
    from app.agents.scorer import _norm_semantic
    b = _biz("bad").model_copy(update={"raw_tags": {"_semantic_score": "garbage"}})
    assert _norm_semantic(b) == 0.0


def test_weights_redistribute_when_semantic_enabled(monkeypatch):
    """When semantic is on, other weights shrink so total stays ~1.0."""
    from app.config import get_config
    cfg = get_config()
    cfg["semantic"]["enabled"] = True
    try:
        w = _weights_for(_intent(filters=[]))
        assert "semantic" in w
        assert w["semantic"] == pytest.approx(cfg["semantic"]["weight_when_enabled"])
        assert sum(w.values()) == pytest.approx(1.0, abs=0.01)
    finally:
        cfg["semantic"]["enabled"] = False
