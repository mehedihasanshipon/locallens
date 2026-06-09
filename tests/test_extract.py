"""Pure unit tests for regex extractors. No network."""
from __future__ import annotations

import pytest

from app.agents.extract import extract_factual_tokens, extract_rating, extract_review_count


# ---------- extract_rating ----------

@pytest.mark.parametrize("text,expected", [
    ("4.3 stars", 4.3),
    ("Rated 4.5 out of 5", 4.5),
    ("4.0 (348 reviews)", 4.0),
    ("Rating: 4.2", 4.2),
    ("4.6/5", 4.6),
    ("Score 3.9/5 on Yelp", 3.9),
])
def test_extract_rating_single(text, expected):
    assert extract_rating([text]) == expected


def test_extract_rating_median_across_snippets():
    """Three snippets, ratings 3.5, 4.0, 4.5 → median 4.0."""
    snippets = ["rated 3.5 out of 5", "4.0/5 stars", "Rating: 4.5"]
    assert extract_rating(snippets) == 4.0


def test_extract_rating_none_when_no_signal():
    assert extract_rating(["this place is great", "loved the food"]) is None


def test_extract_rating_ignores_out_of_range():
    """A spurious '7.5' should be ignored — outside 0-5."""
    assert extract_rating(["bus 7.5 minutes away"]) is None


def test_extract_rating_empty_input():
    assert extract_rating([]) is None


# ---------- extract_review_count ----------

@pytest.mark.parametrize("text,expected", [
    ("(348 reviews)", 348),
    ("based on 130 reviews", 130),
    ("288 Reviews", 288),
    ("1 review", 1),
])
def test_extract_review_count_single(text, expected):
    assert extract_review_count([text]) == expected


def test_extract_review_count_takes_max():
    """When multiple counts appear, pick the most authoritative (largest)."""
    snippets = ["(10 reviews)", "based on 150 reviews on Google", "5 reviews on Foursquare"]
    assert extract_review_count(snippets) == 150


def test_extract_review_count_none_when_absent():
    assert extract_review_count(["great food", "friendly staff"]) is None


def test_extract_review_count_ignores_unrelated_numbers():
    """Random '5 minutes', '$10', etc. should not be picked up."""
    assert extract_review_count(["5 minutes drive", "$10 entree"]) is None


# ---------- extract_factual_tokens ----------

def test_factual_tokens_includes_numbers():
    tokens = extract_factual_tokens("Open until 9pm with a 4.5 rating")
    assert "9" in tokens
    assert "4.5" in tokens


def test_factual_tokens_includes_dollar():
    tokens = extract_factual_tokens("Mains around $25")
    assert "$25" in tokens


def test_factual_tokens_includes_proper_phrases():
    tokens = extract_factual_tokens("Located at Quail Hill Parkway in Irvine California")
    assert "Quail Hill Parkway" in tokens
    assert "Irvine California" in tokens


def test_factual_tokens_skips_single_words():
    """Single capitalized word (sentence start) shouldn't be flagged as a fact."""
    tokens = extract_factual_tokens("Sushi is great")
    assert "Sushi" not in tokens


# ---------- summarizer hallucination check ----------

def test_check_grounded_passes_when_all_in_context():
    from app.agents.summarizer import _check_grounded
    context = "Niko Niko Sushi located on Irvine Boulevard with 4.5 stars and 348 reviews"
    summary = "Niko Niko Sushi has 4.5 stars based on 348 reviews."
    grounded, unsourced = _check_grounded(summary, context)
    assert grounded
    assert unsourced == []


def test_check_grounded_fails_on_invented_number():
    from app.agents.summarizer import _check_grounded
    context = "Niko Niko Sushi has 4.5 stars"
    summary = "Niko Niko Sushi has 4.5 stars and 999 reviews"  # 999 not in context
    grounded, unsourced = _check_grounded(summary, context)
    assert not grounded
    assert "999" in unsourced


def test_check_grounded_fails_on_invented_phrase():
    from app.agents.summarizer import _check_grounded
    context = "Acme Sushi serves fresh fish"
    summary = "Acme Sushi has Michelin Star Rating"
    grounded, unsourced = _check_grounded(summary, context)
    assert not grounded
    assert any("Michelin" in u for u in unsourced)
