"""End-to-end pipeline eval — spec §6.1 acceptance: 20+ query types, 85% pass.

Each query expects:
- Pipeline completes without exception
- Returns >=1 result (ideally count)
- All summaries are non-empty
- Hallucination check: per spec §6.1 "no hallucinated facts" — every summary's
  factual tokens (numbers, proper nouns) must appear in scraped review context.

These are SLOW (each query ~6-10s). Run with: uv run pytest tests/test_pipeline_eval.py
"""
from __future__ import annotations

import pytest

from app.agents.extract import extract_factual_tokens
from app.agents.summarizer import _build_context_str, _check_grounded
from app.pipeline import run

# 20 diverse query types across 5+ categories per spec §6.1.
QUERIES = [
    # Restaurants
    "best 3 sushi restaurants in Irvine CA",
    "top 2 italian restaurants in Brooklyn NY",
    "3 thai restaurants in Austin TX",
    "2 mexican restaurants in Los Angeles",
    "best 2 vegetarian restaurants in Portland OR",
    # Cafes / drinks
    "best 2 coffee shops in Seattle WA",
    "top 2 cafes near downtown Austin",
    "2 bars in Brooklyn NY",
    # Retail
    "2 grocery stores near zip code 10001",
    "best 2 bookstores in San Francisco CA",
    # Healthcare
    "2 pharmacies in Boston MA",
    "best 2 dentists in Irvine CA",
    # Workspace / business
    "2 co-working spaces in Austin TX",
    "best 2 tax filing companies in Los Angeles",
    # Fitness / wellness
    "2 gyms in Seattle WA",
    "2 yoga studios in Austin TX",
    # Misc
    "2 dog parks in Austin TX",
    "2 hotels in San Francisco CA",
    "best 2 hospitals in Boston MA",
    "2 gas stations in Houston TX",
]


@pytest.mark.parametrize("query", QUERIES)
def test_query_returns_results_and_summaries(query):
    resp = run(query)
    assert len(resp.results) >= 1, f"{query!r}: zero results"
    for r in resp.results:
        assert r.summary and r.summary.strip(), f"{query!r}: empty summary for {r.name!r}"
        assert r.composite_score > 0, f"{query!r}: zero score for {r.name!r}"


@pytest.mark.parametrize("query", QUERIES[:10])  # subset for speed
def test_summaries_are_grounded(query):
    """Spec §6.1: no hallucinated facts. Every factual token in each summary
    must appear in the scraped review context."""
    resp = run(query)
    for r in resp.results:
        context = _build_context_str(r)
        grounded, unsourced = _check_grounded(r.summary, context)
        assert grounded, \
            f"{query!r}: {r.name!r} summary has unsourced tokens {unsourced[:3]}: {r.summary!r}"
