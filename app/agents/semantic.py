"""Semantic similarity ranker.

Embed query + each business's text-blob via a small sentence-transformer model.
Cosine similarity becomes an extra signal the scorer can weight, alongside
rating / review_count / sentiment / recency.

Useful when the user's query is fuzzy ("places to work with a laptop") and
plain category-tag matching is too rigid.

OFF BY DEFAULT — model load is ~80MB + torch tax. Flip `semantic.enabled: true`
in config.yaml. ChromaDB unused in MVP (in-memory cosine is plenty for N<50);
hook in later for persistent collections.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from app.schemas import BusinessListing

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_model():
    """Load paraphrase-MiniLM-L6-v2 once. ~80MB first download to ~/.cache/huggingface/."""
    from sentence_transformers import SentenceTransformer
    log.info("loading sentence-transformer paraphrase-MiniLM-L6-v2 (first call ~80MB download)")
    return SentenceTransformer("paraphrase-MiniLM-L6-v2")


def _listing_text(listing: BusinessListing) -> str:
    """Flatten a listing's identifying text for embedding."""
    parts: list[str] = [listing.name]
    if listing.address:
        parts.append(listing.address)
    tags = listing.raw_tags or {}
    for key in ("cuisine", "amenity", "shop", "office", "leisure", "auto_category"):
        if v := tags.get(key):
            parts.append(str(v))
    if listing.review_texts:
        parts.append(" ".join(listing.review_texts[:2])[:500])
    return " | ".join(parts)


def similarity_scores(query: str, listings: list[BusinessListing]) -> list[float]:
    """Cosine similarity between query and each listing, normalized to 0..1."""
    if not listings:
        return []
    model = _get_model()
    texts = [_listing_text(l) for l in listings]
    embeddings = model.encode([query] + texts, convert_to_numpy=True, normalize_embeddings=True)
    q_emb = embeddings[0]
    item_embs = embeddings[1:]
    # normalize_embeddings=True → dot product is cosine. Maps roughly to [-1, 1];
    # clamp negatives to 0 (irrelevant) and keep [0, 1] for the scorer.
    sims = item_embs @ q_emb
    return [float(max(0.0, s)) for s in sims]


def annotate(listings: list[BusinessListing], query: str) -> list[BusinessListing]:
    """Stash semantic similarity in raw_tags so the scorer can read it without schema change."""
    scores = similarity_scores(query, listings)
    return [
        l.model_copy(update={
            "raw_tags": {**(l.raw_tags or {}), "_semantic_score": f"{s:.4f}"}
        })
        for l, s in zip(listings, scores)
    ]
