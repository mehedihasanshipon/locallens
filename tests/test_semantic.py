"""Stretch #3 — semantic ranker tests.

Loads the sentence-transformer model (~80MB cached). First run may download.
"""
from __future__ import annotations

from app.agents.semantic import annotate, _listing_text, similarity_scores
from app.schemas import BusinessListing


def _make(name, tags=None, address="", review_texts=None):
    return BusinessListing(
        name=name, address=address,
        raw_tags=tags or {}, review_texts=review_texts or [],
    )


def test_listing_text_includes_name_and_tags():
    b = _make("Acme Sushi", tags={"cuisine": "sushi", "amenity": "restaurant"})
    text = _listing_text(b)
    assert "Acme Sushi" in text
    assert "sushi" in text
    assert "restaurant" in text


def test_similarity_scores_empty():
    assert similarity_scores("anything", []) == []


def test_similarity_high_for_matching_concept():
    listings = [
        _make("Quiet Workspace Co", tags={"amenity": "coworking_space"},
              review_texts=["good wifi, plenty of outlets, friendly staff"]),
        _make("Burger Palace", tags={"amenity": "fast_food", "cuisine": "burger"}),
    ]
    scores = similarity_scores("place to work with my laptop and good coffee", listings)
    assert len(scores) == 2
    assert all(0.0 <= s <= 1.0 for s in scores)
    # Coworking should outrank burger joint on this fuzzy query.
    assert scores[0] > scores[1], f"got {scores}"


def test_similarity_high_for_cuisine_match():
    listings = [
        _make("Tokyo Bay Sushi", tags={"cuisine": "sushi"}),
        _make("Pasta House", tags={"cuisine": "italian"}),
    ]
    scores = similarity_scores("japanese sushi restaurant", listings)
    assert scores[0] > scores[1]


def test_annotate_stashes_score_in_raw_tags():
    listings = [_make("Cafe Mocha", tags={"amenity": "cafe"})]
    out = annotate(listings, "coffee shop")
    assert "_semantic_score" in (out[0].raw_tags or {})
    score = float(out[0].raw_tags["_semantic_score"])
    assert 0.0 <= score <= 1.0


def test_annotate_preserves_existing_tags():
    b = _make("X", tags={"amenity": "cafe", "addr:city": "Austin"})
    out = annotate([b], "coffee")
    assert out[0].raw_tags["amenity"] == "cafe"
    assert out[0].raw_tags["addr:city"] == "Austin"
    assert "_semantic_score" in out[0].raw_tags
