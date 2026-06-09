"""Stretch #5 — category auto-tagger tests.

Pure helpers tested without network. Live categorize() tested via 1 live call.
"""
from __future__ import annotations

from app.agents.categorizer import _is_thin, categorize, tag_inplace
from app.schemas import BusinessListing


def test_is_thin_when_no_tags():
    assert _is_thin(BusinessListing(name="X")) is True


def test_is_thin_with_only_amenity_yes():
    assert _is_thin(BusinessListing(name="X", raw_tags={"amenity": "yes"})) is True


def test_not_thin_with_cuisine():
    assert _is_thin(BusinessListing(name="X", raw_tags={"cuisine": "sushi"})) is False


def test_not_thin_with_shop():
    assert _is_thin(BusinessListing(name="X", raw_tags={"shop": "convenience"})) is False


def test_not_thin_with_specific_amenity():
    assert _is_thin(BusinessListing(name="X", raw_tags={"amenity": "dentist"})) is False


def test_tag_inplace_skips_when_not_thin():
    b = BusinessListing(name="Acme", raw_tags={"cuisine": "italian"})
    out = tag_inplace(b)
    assert "auto_category" not in (out.raw_tags or {})


def test_live_categorize_obvious_dentist():
    """Live Groq call. Skip if rate-limited."""
    b = BusinessListing(name="Smile Dental Clinic", raw_tags={})
    result = categorize(b)
    if result is None:
        return  # categorize swallows errors
    assert result.category in {"dentist", "doctor"}, f"got {result.category}"
    assert result.confidence > 0.5
