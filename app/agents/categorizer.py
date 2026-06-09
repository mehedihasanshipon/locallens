"""Zero-shot category tagging.

When OSM business has thin tags (no cuisine, no shop, no specific amenity), ask the
LLM to classify into one of a fixed taxonomy. Result is added to raw_tags so
downstream code (scorer, summarizer) sees a usable category.

Cached per business name + raw_tags hash to avoid repeat LLM calls.
"""
from __future__ import annotations

import hashlib
import logging
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.cache import get_cache
from app.config import get_config
from app.llm import RETRY_KW, get_llm
from app.schemas import BusinessListing

log = logging.getLogger(__name__)

# Taxonomy mirrors keys in config.yaml osm_category_map so it's discoverable downstream.
CategoryLabel = Literal[
    "sushi", "restaurant", "cafe", "bar", "grocery", "dentist", "doctor",
    "gym", "yoga", "meditation", "coworking", "tax", "pharmacy",
    "hotel", "bookstore", "dog_park", "gas_station", "other",
]


class CategoryResult(BaseModel):
    category: CategoryLabel = Field(description="Best-fit category from the fixed taxonomy")
    confidence: float = Field(ge=0.0, le=1.0)


_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Classify a business into ONE category from this fixed list:
sushi, restaurant, cafe, bar, grocery, dentist, doctor, gym, yoga, meditation,
coworking, tax, pharmacy, hotel, bookstore, dog_park, gas_station, other.

Use 'other' only when none of the above clearly fits.
Return confidence 0.0-1.0 reflecting your certainty."""),
    ("human", "Business name: {name}\nOSM tags: {tags}\nAddress: {address}"),
])


def _is_thin(listing: BusinessListing) -> bool:
    """True if OSM gave us nothing specific to work with."""
    t = listing.raw_tags or {}
    has_specific = bool(
        t.get("cuisine")
        or t.get("shop")
        or (t.get("amenity") and t["amenity"] not in {"yes", "place_of_worship"})
        or t.get("office")
    )
    return not has_specific


def _cache_key(listing: BusinessListing) -> str:
    blob = listing.name + "|" + str(sorted((listing.raw_tags or {}).items()))
    return "cat:" + hashlib.md5(blob.encode()).hexdigest()[:16]


def categorize(listing: BusinessListing) -> CategoryResult | None:
    """Return a CategoryResult; None when listing already has a specific tag."""
    if not _is_thin(listing):
        return None

    cache = get_cache()
    key = _cache_key(listing)
    if (hit := cache.get(key)) is not None:
        return CategoryResult.model_validate(hit)

    llm = get_llm(purpose="intent")
    chain = (_PROMPT | llm.with_structured_output(CategoryResult)).with_retry(**RETRY_KW)
    try:
        result = chain.invoke({
            "name": listing.name,
            "tags": str(listing.raw_tags or {}),
            "address": listing.address or "",
        })
    except Exception as e:
        log.warning("categorize failed for %r: %s", listing.name, e)
        return None

    cache.set(key, result.model_dump(), expire=get_config()["cache"]["ttl_seconds"])
    return result


def tag_inplace(listing: BusinessListing) -> BusinessListing:
    """Add `auto_category` + `auto_category_confidence` to raw_tags when thin.
    Returns a new listing — input not mutated."""
    cat = categorize(listing)
    if cat is None or cat.confidence < 0.5:
        return listing
    new_tags = dict(listing.raw_tags or {})
    new_tags["auto_category"] = cat.category
    new_tags["auto_category_confidence"] = f"{cat.confidence:.2f}"
    return listing.model_copy(update={"raw_tags": new_tags})
