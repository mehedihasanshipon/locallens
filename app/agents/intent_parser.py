"""Module A — Intent Parser.

Turn raw user query into structured Intent. LLM extracts fields via
Pydantic schema-bound output.

Week 2 hardening:
- Few-shot examples in prompt
- Explicit rules for count / radius / filters / location
- Retry wrapper for parse failures
- Miles → km conversion handled in prompt
"""
from __future__ import annotations

import logging
import re
import time

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate

from app.llm import RETRY_KW, get_llm
from app.schemas import Intent

log = logging.getLogger(__name__)

# Math belongs in code, not in the LLM. Pre-convert miles → km before the model sees it.
_MILES_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:miles?|mi\b)", re.IGNORECASE)


def _preprocess(query: str) -> str:
    """Deterministic unit normalization. LLM was unreliable on 'X miles' → km."""
    def repl(m: re.Match[str]) -> str:
        miles = float(m.group(1))
        km = round(miles * 1.609, 1)
        return f"{km} km"
    return _MILES_RE.sub(repl, query)

SYSTEM = """You extract structured search intent from a user's natural-language query.
You return ONLY the structured object. The system handles BOTH:

  - INFO queries: general knowledge / web Q&A (no location ranking)
      "what is React", "Bangladesh population 2025", "how does JWT work",
      "latest news about SpaceX", "explain quantum computing"
  - DISCOVER queries: ranked lists of local businesses/services
      "best 3 sushi in Irvine CA", "top hospitals in Dhaka", "cafes near me"

EXTRACTION RULES — apply in order:

0) MODE — most important. Choose:
   - "info"     when query asks for knowledge, news, definitions, how-to,
                explanations, or anything that doesn't need a geographic list.
   - "discover" when query asks for places, businesses, services, or local
                providers — anything that implies a ranked list of physical
                spots near a location.
   - Default to "info" when ambiguous (faster, lighter pipeline).

1) COUNT — user's literal number ("best 5 X", "top 4 Y"). Default 5.

2) CATEGORY / TOPIC — short concrete noun phrase. For info: the subject
   ("React framework", "Bangladesh population"). For discover: business
   category ("sushi restaurant", "tax filing company"). Strip "best", "top",
   numbers, etc.

3) LOCATION — for discover only; "" for info.
   - "near me", "around me" → "near_me"
   - Named city/state/area as written ("Irvine CA", "Dhaka Bangladesh",
     "downtown Austin", "Silicon Valley")
   - 5-digit numeric → "10001, USA"
   - 6-digit numeric → as written (could be Bangladesh, India zip)

4) COUNTRY — ISO code or country name when the query implies a country
   ("in Bangladesh" → "BD", "Germany" → "DE", "USA" → "US"). Empty if local query
   or near-me. Used to bias SearXNG + Nominatim.

5) LANGUAGE — ISO 639-1 ("en", "bn", "de", "fr"). Default "en". Use "bn" only
   when the user writes Bengali script or explicitly asks for Bangla.

6) RADIUS_KM — default 5.0. "X km" → X. "X miles" → X*1.609. (Already
   pre-converted; trust the value in the query.)

7) SORT_BY — rating / distance / review_count / price / relevance.
   - "best", "top", "highly rated" → rating  (discover)
   - "latest", "recent", "newest" → relevance (info, news)
   - "closest", "nearest" → distance
   - "cheapest", "affordable" → price
   - Default: discover → rating; info → relevance

8) FILTERS — short tags as applicable: open_now, weekends, affordable,
   highly_rated, vegetarian, vegan, halal, kosher, news, recent.

Examples below show expected output. Match these closely.

Example A (info, no location)
Query: "what is React"
→ mode="info", category="React framework", count=5, location="", country="",
  language="en", sort_by="relevance", filters=[]

Example B (info, news)
Query: "latest news about SpaceX Starship"
→ mode="info", category="SpaceX Starship", count=5, location="", country="",
  language="en", sort_by="relevance", filters=["news","recent"]

Example C (info, country-flavored)
Query: "population of Bangladesh in 2025"
→ mode="info", category="Bangladesh population 2025", count=5, country="BD",
  language="en", sort_by="relevance", filters=[]

Example D (info, Bengali)
Query: "ঢাকার আবহাওয়া কেমন"
→ mode="info", category="Dhaka weather", country="BD", language="bn",
  count=5, sort_by="relevance", filters=[]

Example E (discover, local)
Query: "best 3 sushi restaurants near me"
→ mode="discover", category="sushi restaurant", count=3, location="near_me",
  country="", language="en", sort_by="rating", filters=[]

Example F (discover, international)
Query: "top 5 hospitals in Dhaka Bangladesh"
→ mode="discover", category="hospital", count=5, location="Dhaka Bangladesh",
  country="BD", language="en", sort_by="rating", filters=[]

Example G (discover, filters)
Query: "affordable yoga studios near downtown Seattle"
→ mode="discover", category="yoga studio", count=5, location="downtown Seattle",
  country="US", language="en", sort_by="price", filters=["affordable"]

Example H (info, technical)
Query: "explain how JWT authentication works"
→ mode="info", category="JWT authentication", count=5, location="", country="",
  language="en", sort_by="relevance", filters=[]
"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "{query}"),
])

# Follow-up prompt: previous query context is injected before the user's new query.
FOLLOWUP_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM + """

FOLLOW-UP MODE:
The user has already asked a previous question and received results. They now
refine. Carry over fields from PREVIOUS INTENT that the new query does not
override. Common refinements:
  - "cheaper ones" / "more affordable" → keep category+location, add filter "affordable", sort_by=price
  - "open now" → add filter "open_now"
  - "in [different city]" → change location only
  - "show me more" → keep everything, bump count
  - "highly rated only" → add filter "highly_rated", keep rest
"""),
    ("human", "PREVIOUS INTENT: {prior}\nNEW QUERY: {query}"),
])

MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 0.5


def parse(query: str, *, max_retries: int = MAX_RETRIES,
          prior_intent: Intent | None = None) -> Intent:
    """Parse with retry on schema/parse failure. Raises after all retries exhausted.
    When `prior_intent` is provided, treats `query` as a follow-up and merges
    unspecified fields from the prior intent."""
    if not query or not query.strip():
        raise ValueError("query is empty")

    normalized_query = _preprocess(query)

    llm = get_llm(purpose="intent")
    if prior_intent is None:
        chain = (PROMPT | llm.with_structured_output(Intent)).with_retry(**RETRY_KW)
        invoke_kwargs = {"query": normalized_query}
    else:
        chain = (FOLLOWUP_PROMPT | llm.with_structured_output(Intent)).with_retry(**RETRY_KW)
        invoke_kwargs = {"query": normalized_query, "prior": prior_intent.model_dump_json()}

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return chain.invoke(invoke_kwargs)
        except (OutputParserException, ValueError, TypeError) as e:
            last_err = e
            log.warning("intent parse attempt %d/%d failed: %s", attempt, max_retries, e)
            if attempt < max_retries:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)

    raise RuntimeError(f"intent parser failed after {max_retries} attempts: {last_err}")


if __name__ == "__main__":
    examples = [
        "Find me the best 3 sushi restaurants near me",
        "Give me 5 tax filing companies near Irvine CA",
        "Top 4 grocery stores near zip code 10001",
        "Best co-working spaces open on weekends in Austin",
        "3 highly rated dentists within 10km of me",
        "Affordable yoga studios near downtown Seattle",
    ]
    for q in examples:
        print(f"\nQUERY: {q}")
        print(parse(q).model_dump_json(indent=2))
