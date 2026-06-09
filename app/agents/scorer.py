"""Module E — Scoring Engine.

Composite score on 0-100 scale. Weights from config.yaml.
"""
from __future__ import annotations

import math

from app.config import get_config
from app.schemas import BusinessListing, Intent


def _norm_rating(rating: float | None) -> float:
    """0-5 stars → 0-100."""
    if rating is None:
        return 0.0
    return min(rating, 5.0) / 5.0 * 100.0


def _norm_review_count(count: int) -> float:
    """log scale 0-100. 1 review ~ 0, 500 reviews ~ 100."""
    if count <= 0:
        return 0.0
    return min(math.log10(count + 1) / math.log10(501) * 100.0, 100.0)


def _norm_sentiment(score: float | None) -> float:
    """0-1 → 0-100."""
    return (score or 0.0) * 100.0


def _norm_recency(_listing: BusinessListing) -> float:
    """Placeholder until we scrape review timestamps (Week 4). Constant 70."""
    return 70.0


def _norm_semantic(listing: BusinessListing) -> float:
    """Read semantic similarity stashed by app.agents.semantic.annotate(). 0..100."""
    tag = (listing.raw_tags or {}).get("_semantic_score")
    if tag is None:
        return 0.0
    try:
        return min(100.0, max(0.0, float(tag) * 100.0))
    except (TypeError, ValueError):
        return 0.0


def _weights_for(intent: Intent) -> dict[str, float]:
    cfg = get_config()["scoring"]
    weights = dict(cfg["weights"])
    overrides = cfg.get("category_overrides", {})
    for filt in intent.filters:
        if filt in overrides:
            weights.update(overrides[filt])
    # When semantic ranking is enabled, redistribute weight from other signals.
    sem_cfg = get_config().get("semantic", {})
    if sem_cfg.get("enabled"):
        share = float(sem_cfg.get("weight_when_enabled", 0.15))
        weights["semantic"] = share
        # Shrink the others proportionally so total stays at 1.0.
        other_keys = [k for k in weights if k != "semantic"]
        other_total = sum(weights[k] for k in other_keys)
        if other_total > 0:
            scale = (1.0 - share) / other_total
            for k in other_keys:
                weights[k] *= scale
    return weights


def score_one(listing: BusinessListing, intent: Intent) -> float:
    w = _weights_for(intent)
    return round(
        w["rating"] * _norm_rating(listing.rating)
        + w["review_count"] * _norm_review_count(listing.review_count)
        + w["sentiment"] * _norm_sentiment(listing.sentiment_score)
        + w["recency"] * _norm_recency(listing)
        + w.get("semantic", 0.0) * _norm_semantic(listing),
        2,
    )


def rank(listings: list[BusinessListing], intent: Intent) -> list[BusinessListing]:
    scored = [l.model_copy(update={"composite_score": score_one(l, intent)}) for l in listings]
    scored.sort(key=lambda l: l.composite_score, reverse=True)
    return scored[: intent.count]
