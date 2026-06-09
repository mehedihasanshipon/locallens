"""Module F — LLM Summarizer.

Generate 2-3 sentence summary per result. Strict grounding: only use facts in CONTEXT.

Week 5 hardening:
- Hallucination check: extract numeric + named-entity tokens from summary, verify
  each appears in the source context. If a claim is unsourced → regenerate once
  with stricter prompt. After second failure, fall back to a safe template summary.
- Lower temperature for less drift.
- Parallel summarization preserved from Week 4.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from langchain_core.prompts import ChatPromptTemplate

from app.agents.extract import extract_factual_tokens
from app.llm import RETRY_KW, get_llm
from app.schemas import BusinessListing

log = logging.getLogger(__name__)

SYSTEM = """You write short, factual summaries of local businesses for a search results page.

STRICT RULES:
- Use ONLY facts present in the CONTEXT below. Never invent details.
- 2-3 sentences max. Plain English. No marketing fluff.
- Mention: what stands out, who it suits, one concrete detail from reviews if available.
- If data is sparse, say so honestly — do not pad with generic claims.
- Numbers, named dishes, neighborhoods, people's names MUST come from the context.
  If you cannot cite a specific detail, write a generic sentence instead of inventing one."""

USER = """CONTEXT:
- Name: {name}
- Address: {address}
- Rating: {rating} ({review_count} reviews)
- Sentiment score (0-1): {sentiment}
- Composite score (0-100): {score}
- Hours: {hours}
- Review excerpts:
{reviews}

Write the summary now."""

STRICTER_USER = """The previous summary contained unsourced claims. Regenerate using ONLY
text that appears verbatim in the review excerpts. Avoid invented numbers, dish names,
person names, or neighborhoods not present below.

CONTEXT:
- Name: {name}
- Address: {address}
- Rating: {rating} ({review_count} reviews)
- Review excerpts:
{reviews}

Write the summary now."""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", USER)])
STRICT_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", STRICTER_USER)])


def _build_context_str(listing: BusinessListing) -> str:
    """The full corpus the summary should ground against. Hallucination check searches here."""
    parts: list[str] = [
        listing.name,
        listing.address or "",
        f"rating {listing.rating}" if listing.rating else "",
        f"{listing.review_count} reviews",
    ]
    parts.extend(listing.review_texts)
    if listing.raw_tags:
        parts.append(" ".join(str(v) for v in listing.raw_tags.values() if isinstance(v, str)))
    return " ".join(parts)


def _check_grounded(summary: str, context: str) -> tuple[bool, list[str]]:
    """Return (is_grounded, unsourced_tokens). A token is sourced if its case-folded form
    appears as a substring in case-folded context."""
    tokens = extract_factual_tokens(summary)
    ctx_lower = context.lower()
    unsourced = [t for t in tokens if t.lower() not in ctx_lower]
    return (len(unsourced) == 0, unsourced)


def _fallback_summary(listing: BusinessListing) -> str:
    """Safe, generic summary used when LLM keeps hallucinating."""
    bits: list[str] = [listing.name]
    if listing.address:
        bits.append(f"located at {listing.address}")
    if listing.rating:
        bits.append(f"with a {listing.rating}-star rating")
    if listing.review_count:
        bits.append(f"based on {listing.review_count} reviews")
    if listing.low_confidence:
        return ". ".join(bits) + ". Limited review data available."
    return ". ".join(bits) + "."


def _render(prompt_template: ChatPromptTemplate, listing: BusinessListing) -> str:
    llm = get_llm(purpose="summary")
    chain = (prompt_template | llm).with_retry(**RETRY_KW)
    reviews_block = "\n".join(f"  • {t}" for t in listing.review_texts) or "  • (none)"
    out = chain.invoke({
        "name": listing.name,
        "address": listing.address or "(address not listed)",
        "rating": listing.rating if listing.rating is not None else "n/a",
        "review_count": listing.review_count,
        "sentiment": f"{listing.sentiment_score:.2f}" if listing.sentiment_score else "n/a",
        "score": listing.composite_score,
        "hours": listing.hours or "n/a",
        "reviews": reviews_block,
    })
    return out.content.strip() if hasattr(out, "content") else str(out).strip()


def summarize(listing: BusinessListing) -> str:
    context = _build_context_str(listing)

    summary = _render(PROMPT, listing)
    grounded, unsourced = _check_grounded(summary, context)
    if grounded:
        return summary

    log.info("hallucination check: %d unsourced token(s) in %r summary, retrying strict: %s",
             len(unsourced), listing.name, unsourced[:3])
    summary = _render(STRICT_PROMPT, listing)
    grounded, unsourced = _check_grounded(summary, context)
    if grounded:
        return summary

    log.warning("falling back to template summary for %r (still %d unsourced)",
                listing.name, len(unsourced))
    return _fallback_summary(listing)


def summarize_all(listings: list[BusinessListing]) -> list[BusinessListing]:
    """Parallel summarization with hallucination check per result."""
    if not listings:
        return []
    with ThreadPoolExecutor(max_workers=min(3, len(listings))) as pool:
        summaries = list(pool.map(summarize, listings))
    return [l.model_copy(update={"summary": s}) for l, s in zip(listings, summaries)]
