"""Sentiment module tests.

Live Groq calls. Test ordering (positive > neutral > negative) rather than absolute scores,
since LLM scores aren't perfectly deterministic.
"""
from __future__ import annotations

import pytest

from app.agents.sentiment import aggregate_score, score_texts


POSITIVE = [
    "Amazing experience, the staff was so friendly and the food was incredible!",
    "Loved every minute, highly recommend, will come back.",
]
NEUTRAL = [
    "It was okay, nothing special but not bad either.",
    "Service was fine, average food.",
]
NEGATIVE = [
    "Terrible service, food was cold, never coming back. Worst experience.",
    "Awful. The staff was rude and the place was dirty.",
]


def test_score_texts_returns_one_score_per_input():
    out = score_texts(POSITIVE[:1])
    assert len(out) == 1
    assert 0.0 <= out[0] <= 1.0


def test_score_texts_empty_input():
    assert score_texts([]) == []


def test_positive_scores_higher_than_negative():
    pos = aggregate_score(POSITIVE)
    neg = aggregate_score(NEGATIVE)
    assert pos > neg + 0.2, f"pos={pos}, neg={neg}"


def test_positive_above_neutral():
    pos = aggregate_score(POSITIVE)
    neu = aggregate_score(NEUTRAL)
    assert pos > neu, f"pos={pos}, neu={neu}"


def test_aggregate_score_empty_returns_neutral():
    assert aggregate_score([]) == 0.5
    assert aggregate_score(["", "   "]) == 0.5


def test_aggregate_score_in_range():
    s = aggregate_score(POSITIVE + NEGATIVE)
    assert 0.0 <= s <= 1.0
