"""Info-mode synthesizer.

One LLM call. Takes SearXNG hits → returns grounded answer + source list.
Fast path: ~1.5-3s vs discover's 5-7s.

The model is instructed to use ONLY the snippets in context. The grounding
check from app.agents.summarizer is re-used to flag hallucinations.
"""
from __future__ import annotations

import logging

from langchain_core.prompts import ChatPromptTemplate

from app.agents.extract import extract_factual_tokens
from app.agents.searxng import SearxResult
from app.llm import RETRY_KW, get_llm

log = logging.getLogger(__name__)


SYSTEM = """You are a factual web-search assistant. Given a user's question and
several search snippets, write a concise, well-grounded answer.

STRICT RULES:
- Use ONLY facts present in the SOURCES below. Never invent numbers, names,
  dates, or claims not in the snippets.
- 3-6 sentences. Plain English. No bullet points unless the question explicitly
  asks for a list.
- Cite source numbers inline like [1], [2] for each substantive claim.
- If the sources contradict, mention the disagreement briefly.
- If the sources don't contain enough information to answer, say so honestly —
  do NOT pad with general knowledge.
- Match the language of the user's question.

OUTPUT FORMAT:
Just the answer text. Source URLs appear separately, so don't list them yourself."""


USER = """QUESTION: {query}

SOURCES:
{sources_block}

Write the answer now."""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", USER)])


def _format_sources(hits: list[SearxResult]) -> str:
    out_lines: list[str] = []
    for i, h in enumerate(hits, 1):
        snippet = (h.content or h.title).strip()
        if len(snippet) > 600:
            snippet = snippet[:600] + "…"
        out_lines.append(f"[{i}] {h.title}\n    {snippet}\n    ({h.url})")
    return "\n\n".join(out_lines) if out_lines else "(no sources retrieved)"


def synthesize(query: str, hits: list[SearxResult]) -> tuple[str, list[dict]]:
    """Return (answer_text, sources_list).

    sources_list items: {n, title, url, engine}
    """
    if not hits:
        return ("No web search results were available to answer this question.", [])

    llm = get_llm(purpose="summary")
    chain = (PROMPT | llm).with_retry(**RETRY_KW)
    out = chain.invoke({
        "query": query,
        "sources_block": _format_sources(hits),
    })
    answer = (out.content if hasattr(out, "content") else str(out)).strip()

    sources = [
        {"n": i, "title": h.title, "url": h.url, "engine": h.engine}
        for i, h in enumerate(hits, 1)
    ]
    return answer, sources


def check_grounded(answer: str, hits: list[SearxResult]) -> tuple[bool, list[str]]:
    """Same grounding logic as summarizer — verify factual tokens appear in sources."""
    if not hits:
        return True, []
    context = " ".join((h.title + " " + h.content) for h in hits).lower()
    tokens = extract_factual_tokens(answer)
    unsourced = [t for t in tokens if t.lower() not in context]
    return len(unsourced) == 0, unsourced
