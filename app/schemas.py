"""Pydantic schemas. Single source of truth for shapes flowing through the pipeline."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


QueryMode = Literal["info", "discover", "auto"]


class Intent(BaseModel):
    """Structured form of the user's natural-language query.

    The schema covers two query families:
      - 'info'    — general knowledge / web Q&A ("what is React", "Bangladesh population")
                    → fast SearXNG + 1 grounded summary, no scoring
      - 'discover'— local business / service ranking ("best 3 cafes in Austin")
                    → full pipeline with reviews, sentiment, scoring
    """

    mode: QueryMode = Field(default="auto",
        description="info = general Q&A; discover = ranked local results; auto = let the LLM decide")
    category: str = Field(description="Topic or business category — keep it specific")
    count: int = Field(default=5, ge=1, le=20, description="How many results to return")

    # Location fields are only meaningful in discover mode; info mode ignores them.
    location: str = Field(default="", description="Raw location string: 'near_me', city, zip, neighborhood, or empty")
    country: str = Field(default="", description="ISO country code or full name for global queries: 'BD', 'US', 'Bangladesh', etc.")
    language: str = Field(default="en", description="ISO 639-1 lang code for SearXNG: 'en', 'bn', 'de', 'fr', ...")
    radius_km: float = Field(default=5.0, ge=0.5, le=50.0)

    sort_by: Literal["rating", "distance", "review_count", "price", "relevance"] = "rating"
    filters: list[str] = Field(default_factory=list,
        description="open_now, affordable, highly_rated, news, recent, ...")


class GeoLocation(BaseModel):
    lat: float
    lng: float
    bbox: tuple[float, float, float, float] = Field(description="south, west, north, east")
    label: str = ""


class BusinessListing(BaseModel):
    name: str
    address: str = ""
    lat: Optional[float] = None
    lng: Optional[float] = None
    source: Literal["overpass", "duckduckgo", "playwright"] = "overpass"
    raw_tags: dict = Field(default_factory=dict)

    rating: Optional[float] = None
    review_count: int = 0
    review_texts: list[str] = Field(default_factory=list)
    sentiment_score: Optional[float] = None
    low_confidence: bool = False

    composite_score: float = 0.0
    summary: str = ""
    hours: Optional[str] = None


class SearchRequest(BaseModel):
    query: str
    user_ip: Optional[str] = None
    session_id: Optional[str] = None


class SearchResponse(BaseModel):
    intent: Intent
    location: Optional[GeoLocation] = None  # None in info mode (no geo resolution)
    results: list[BusinessListing] = Field(default_factory=list)
    answer: str = ""                        # Info-mode synthesized answer
    sources: list[dict] = Field(default_factory=list)  # Info-mode source URLs
    elapsed_ms: int
