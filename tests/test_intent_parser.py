"""Module A — Intent Parser tests.

These are live LLM tests. They hit Groq (free tier). Skip with pytest -m "not live"
once you have a marker config; for now they all run.

We don't assert exact-string equality on category (LLM phrasing varies).
We assert *substring* matches for category and exact values for numeric/enum fields.
"""
from __future__ import annotations

import pytest

from app.agents.intent_parser import parse
from app.schemas import Intent


# (query, must-appear-in-category, expected count, expected location substring or None,
#   expected radius_km or None, expected sort_by or None, must-include filters)
CASES: list[tuple[str, str, int | None, str | None, float | None, str | None, list[str]]] = [
    # Spec §1.4 sample table — must all pass.
    ("Find me the best 3 sushi restaurants near me",
     "sushi", 3, "near_me", 5.0, "rating", []),
    ("Best 5 meditation centers near me",
     "meditation", 5, "near_me", 5.0, "rating", []),
    ("5 tax filing companies in Irvine CA",
     "tax", 5, "Irvine", 5.0, None, []),
    ("Top 4 grocery stores near zip code 10001",
     "grocery", 4, "10001", 5.0, "rating", []),
    ("Best co-working spaces open weekends in Austin",
     "co-working", None, "Austin", 5.0, "rating", ["weekends"]),
    ("3 highly rated dentists within 10km of me",
     "dentist", 3, "near_me", 10.0, "rating", ["highly_rated"]),
    ("Affordable yoga studios near downtown Seattle",
     "yoga studio", None, "Seattle", 5.0, None, ["affordable"]),

    # Count extraction variants.
    ("best 7 cafes near me",
     "cafe", 7, "near_me", None, None, []),
    ("show me 10 pharmacies in Boston",
     "pharmacy", 10, "Boston", None, None, []),
    ("a single bar nearby",
     "bar", None, "near_me", None, None, []),  # no number → default 3 (None means skip check)
    ("two best italian restaurants in Brooklyn",
     "italian", 2, "Brooklyn", None, None, []),

    # Radius extraction.
    ("gyms within 2 km",
     "gym", None, "near_me", 2.0, None, []),
    ("gyms within 5 miles",  # 5 * 1.609 = 8.045 → ~8.0
     "gym", None, "near_me", 8.0, None, []),
    # "vegan" may appear in category OR filters — both valid; checked by custom assertion below.
    ("vegan cafes within 1 mile",  # 1.609
     None, None, "near_me", 1.6, None, []),
    ("hospitals within 20km of downtown Dhaka",
     "hospital", None, "Dhaka", 20.0, None, []),

    # Sort_by variants.
    ("closest gas station",
     "gas", None, "near_me", None, "distance", []),
    ("nearest hospital to me",
     "hospital", None, "near_me", None, "distance", []),
    ("most popular bars in NYC",
     "bar", None, "NYC", None, "review_count", []),
    ("cheapest hotels near Times Square",
     "hotel", None, "Times Square", None, "price", []),

    # Filter extraction.
    ("restaurants open now near me",
     "restaurant", None, "near_me", None, None, ["open_now"]),
    ("places to eat open right now in Austin",
     None, None, "Austin", None, None, ["open_now"]),
    ("budget thai food",
     "thai", None, "near_me", None, "price", ["affordable"]),
    ("vegetarian cafes in Portland",
     "cafe", None, "Portland", None, None, ["vegetarian"]),
    ("halal restaurants near me",
     "restaurant", None, "near_me", None, None, ["halal"]),

    # Location variants.
    ("coffee shops near me",
     "coffee", None, "near_me", None, None, []),
    ("coffee shops around me",
     "coffee", None, "near_me", None, None, []),
    ("coffee shops close to me",
     "coffee", None, "near_me", None, None, []),
    ("bookstores in Silicon Valley",
     "bookstore", None, "Silicon Valley", None, None, []),
    ("pizza in zip code 90210",
     "pizza", None, "90210", None, None, []),

    # Edge cases.
    ("dentist",
     "dentist", None, "near_me", None, None, []),
    ("3 places to eat",
     None, 3, "near_me", None, None, []),
    ("Best 2 dog parks within 1km of downtown Austin",
     "dog park", 2, "Austin", 1.0, "rating", []),
]


def _check(intent: Intent, expected_cat: str | None, count: int | None,
           loc_sub: str | None, radius: float | None,
           sort_by: str | None, filters: list[str]) -> list[str]:
    """Return list of failure messages; empty = pass."""
    fails: list[str] = []
    if expected_cat and expected_cat.lower() not in intent.category.lower():
        fails.append(f"category={intent.category!r} missing {expected_cat!r}")
    if count is not None and intent.count != count:
        fails.append(f"count={intent.count} expected {count}")
    if loc_sub:
        loc = intent.location.lower().replace(" ", "_")
        target = loc_sub.lower().replace(" ", "_")
        if target not in loc and target not in intent.location.lower():
            fails.append(f"location={intent.location!r} missing {loc_sub!r}")
    if radius is not None and abs(intent.radius_km - radius) > 0.5:
        fails.append(f"radius_km={intent.radius_km} expected ≈{radius}")
    if sort_by and intent.sort_by != sort_by:
        fails.append(f"sort_by={intent.sort_by!r} expected {sort_by!r}")
    for f in filters:
        if f not in intent.filters:
            fails.append(f"filters={intent.filters} missing {f!r}")
    return fails


@pytest.mark.parametrize("query,cat,count,loc,radius,sort_by,filters", CASES)
def test_parse(query, cat, count, loc, radius, sort_by, filters):
    intent = parse(query)
    fails = _check(intent, cat, count, loc, radius, sort_by, filters)
    assert not fails, f"\nQuery: {query!r}\nGot: {intent}\nFails: {fails}"


def test_empty_query_raises():
    with pytest.raises(ValueError):
        parse("")


def test_whitespace_query_raises():
    with pytest.raises(ValueError):
        parse("   ")


def test_vegan_anywhere():
    """'vegan' should land in either category or filters."""
    intent = parse("vegan cafes within 1 mile")
    assert "vegan" in intent.category.lower() or "vegan" in intent.filters


def test_preprocess_miles_to_km():
    """Unit conversion is deterministic. Run without LLM."""
    from app.agents.intent_parser import _preprocess
    assert _preprocess("gyms within 5 miles") == "gyms within 8.0 km"
    assert _preprocess("3 mi away") == "4.8 km away"
    assert _preprocess("no miles here") == "no miles here"  # bare word, no number
    assert _preprocess("within 1 mile") == "within 1.6 km"
