"""Extract structured signals (rating, review count) from raw text snippets via regex.

Cheap, deterministic, runs before any LLM call. Replaces sentiment-derived rating
estimates when real numbers are visible in the source text.
"""
from __future__ import annotations

import re
from collections import Counter

# Examples we want to catch:
#   "4.3 stars"
#   "rated 4.5 out of 5"
#   "4.0 (348 reviews)"
#   "4.6/5"
#   "Rating: 4.2"
_RATING_PATTERNS = [
    re.compile(r"(\d\.\d)\s*(?:out\s*of\s*5|/\s*5|stars?)\b", re.IGNORECASE),
    re.compile(r"rated\s*(\d\.\d)", re.IGNORECASE),
    re.compile(r"rating[:\s]+(\d\.\d)\b", re.IGNORECASE),
    re.compile(r"^(\d\.\d)\s*\(", re.MULTILINE),   # "4.0 (348 reviews)"
]

# Examples:
#   "(348 reviews)"
#   "348 reviews"
#   "based on 348 reviews"
#   "288 Reviews"
_REVIEW_COUNT_PATTERNS = [
    re.compile(r"\(?\s*(\d{1,5})\s*reviews?\)?", re.IGNORECASE),
    re.compile(r"based\s+on\s+(\d{1,5})\s+reviews?", re.IGNORECASE),
]


def extract_rating(texts: list[str]) -> float | None:
    """Median of per-snippet ratings. Each snippet contributes at most one value
    (avoids double-counting when multiple regex patterns match the same number)."""
    found: list[float] = []
    for t in texts:
        snippet_vals: set[float] = set()
        for pat in _RATING_PATTERNS:
            for m in pat.finditer(t):
                try:
                    val = float(m.group(1))
                    if 0.0 <= val <= 5.0:
                        snippet_vals.add(val)
                except (ValueError, IndexError):
                    continue
        if snippet_vals:
            # If a snippet has multiple distinct ratings, take the median of those.
            sv = sorted(snippet_vals)
            found.append(sv[len(sv) // 2])
    if not found:
        return None
    found.sort()
    mid = len(found) // 2
    return round(found[mid] if len(found) % 2 else (found[mid - 1] + found[mid]) / 2, 1)


def extract_review_count(texts: list[str]) -> int | None:
    """Max review-count mention (most authoritative source wins)."""
    found: list[int] = []
    for t in texts:
        for pat in _REVIEW_COUNT_PATTERNS:
            for m in pat.finditer(t):
                try:
                    val = int(m.group(1))
                    if 1 <= val <= 100_000:
                        found.append(val)
                except (ValueError, IndexError):
                    continue
    return max(found) if found else None


def extract_factual_tokens(text: str) -> set[str]:
    """Pull out specific factual tokens that a summary could hallucinate:
    numbers, dollar amounts, capitalized multi-word phrases. Used by hallucination check."""
    tokens: set[str] = set()
    # Numbers including decimals and percentages. Lookarounds allow "9pm" (letter trail OK)
    # but prevent splitting longer digit sequences.
    for m in re.finditer(r"(?<!\d)(\d+(?:\.\d+)?%?)", text):
        tokens.add(m.group(1))
    # Dollar amounts $X or $X.XX
    for m in re.finditer(r"\$\d+(?:\.\d+)?", text):
        tokens.add(m.group())
    # Multi-word capitalized phrases (likely named entities — dishes, neighborhoods, people)
    for m in re.finditer(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){1,3}\b", text):
        tokens.add(m.group())
    return tokens
