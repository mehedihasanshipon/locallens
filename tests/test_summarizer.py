"""Module F — Summarizer pure-function tests.

Live LLM-summary tests live in test_pipeline_eval.py. This file covers the helpers.
"""
from __future__ import annotations

from app.agents.summarizer import _build_context_str, _fallback_summary, summarize_all
from app.schemas import BusinessListing


def test_build_context_includes_name_address():
    b = BusinessListing(
        name="Acme Sushi",
        address="123 Main St",
        rating=4.5,
        review_count=42,
        review_texts=["Great fish.", "Cozy spot."],
        raw_tags={"cuisine": "japanese"},
    )
    ctx = _build_context_str(b)
    assert "Acme Sushi" in ctx
    assert "123 Main St" in ctx
    assert "Great fish." in ctx
    assert "42 reviews" in ctx
    assert "japanese" in ctx


def test_build_context_handles_missing_fields():
    b = BusinessListing(name="Bare")
    ctx = _build_context_str(b)
    assert "Bare" in ctx


def test_fallback_summary_includes_name_rating_count():
    b = BusinessListing(name="Acme", address="123 Main", rating=4.0, review_count=20)
    s = _fallback_summary(b)
    assert "Acme" in s
    assert "123 Main" in s
    assert "4.0" in s
    assert "20" in s


def test_fallback_summary_flags_low_confidence():
    b = BusinessListing(name="Sparse", rating=3.0, review_count=2, low_confidence=True)
    s = _fallback_summary(b)
    assert "Limited" in s


def test_fallback_summary_no_address():
    b = BusinessListing(name="NoAddr", rating=4.0, review_count=10)
    s = _fallback_summary(b)
    assert "NoAddr" in s
    assert "located at" not in s


def test_summarize_all_empty_list():
    assert summarize_all([]) == []
