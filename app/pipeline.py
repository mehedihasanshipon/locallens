"""End-to-end orchestrator.

Two entry points:
- run(query)         → sync, returns final SearchResponse. Used by /search.
- run_stream(query)  → generator yielding (event_name, payload) per stage. Used by SSE.

Switch to LangGraph in a later iteration when you need conditional branching/state.
For now, dumb sequence is clearer to read.
"""
from __future__ import annotations

import logging
import time
from typing import Iterator

from concurrent.futures import ThreadPoolExecutor

log = logging.getLogger(__name__)

from app.agents import categorizer, info_synth, intent_parser, location_resolver
from app.agents import review_aggregator, scorer, search_agent, searxng, semantic, summarizer
from app.config import get_config
from app.schemas import SearchResponse
from app.session import Session, get_store
from app.settings import UserSettings


def run(query: str, user_ip: str | None = None,
        session_id: str | None = None,
        settings: UserSettings | None = None) -> SearchResponse:
    """Sync end-to-end. Collects every event from run_stream into a final response.
    Raises RuntimeError if pipeline emits an 'error' event."""
    final: SearchResponse | None = None
    for event, payload in run_stream(query, user_ip, session_id, settings):
        if event == "error":
            d = payload if isinstance(payload, dict) else {"stage": "?", "message": str(payload)}
            raise RuntimeError(f"pipeline failed at {d.get('stage')!r}: {d.get('message')}")
        if event == "done":
            final = payload  # type: ignore[assignment]
    assert final is not None, "pipeline ended without 'done' event"
    return final


def run_stream(query: str, user_ip: str | None = None,
               session_id: str | None = None,
               settings: UserSettings | None = None) -> Iterator[tuple[str, object]]:
    """Dispatcher. Picks info vs discover path based on settings + intent.

    - settings.mode = 'info'     → always run_info_stream
    - settings.mode = 'discover' → always run_discover_stream
    - settings.mode = 'auto'     → parse intent first; intent.mode chooses
    """
    settings = settings or UserSettings()

    if settings.mode == "info":
        yield from run_info_stream(query, session_id, settings)
        return
    if settings.mode == "discover":
        yield from run_discover_stream(query, user_ip, session_id, settings, force_discover=True)
        return

    # auto — peek at intent mode
    store = get_store()
    sess = store.get_or_create(session_id)
    yield ("session", {"id": sess.id, "has_prior": sess.last_intent is not None})

    try:
        intent = intent_parser.parse(query, prior_intent=sess.last_intent)
        yield ("intent", intent)
    except Exception as e:
        yield ("error", {"stage": "intent", "message": str(e)})
        return

    if intent.mode == "discover":
        yield from _continue_discover(query, user_ip, sess, intent, settings)
    else:
        yield from _continue_info(query, sess, intent, settings)


def run_info_stream(query: str, session_id: str | None,
                    settings: UserSettings) -> Iterator[tuple[str, object]]:
    """Fast Q&A path: SearXNG → 1 grounded LLM call → done."""
    store = get_store()
    sess = store.get_or_create(session_id)
    yield ("session", {"id": sess.id, "has_prior": sess.last_intent is not None})

    try:
        intent = intent_parser.parse(query, prior_intent=sess.last_intent)
        # User explicitly requested info mode — force it even if LLM guessed discover.
        intent = intent.model_copy(update={"mode": "info"})
        yield ("intent", intent)
    except Exception as e:
        yield ("error", {"stage": "intent", "message": str(e)})
        return

    yield from _continue_info(query, sess, intent, settings)


def run_discover_stream(query: str, user_ip: str | None, session_id: str | None,
                        settings: UserSettings,
                        force_discover: bool = False) -> Iterator[tuple[str, object]]:
    """Full ranked-list path. Original LocalLens behavior."""
    store = get_store()
    sess = store.get_or_create(session_id)
    yield ("session", {"id": sess.id, "has_prior": sess.last_intent is not None})

    try:
        intent = intent_parser.parse(query, prior_intent=sess.last_intent)
        if force_discover:
            intent = intent.model_copy(update={"mode": "discover"})
        yield ("intent", intent)
    except Exception as e:
        yield ("error", {"stage": "intent", "message": str(e)})
        return

    yield from _continue_discover(query, user_ip, sess, intent, settings)


def _continue_info(query: str, sess: Session, intent, settings: UserSettings) -> Iterator[tuple[str, object]]:
    """Tail of the info pipeline — after intent parsing."""
    t0 = time.perf_counter()
    store = get_store()

    # 1. SearXNG meta-search.
    try:
        language = settings.language or intent.language or "en"
        searxng_url = settings.searxng_url
        hits = searxng.search(
            intent.category or query,
            count=intent.count if intent.count > 0 else 5,
            language=language,
            category="news" if "news" in intent.filters or "recent" in intent.filters else "general",
            instance_url=searxng_url,
        )
        yield ("hits", [h.model_dump() for h in hits])
    except Exception as e:
        yield ("error", {"stage": "searxng", "message": str(e)})
        return

    if not hits:
        yield ("error", {"stage": "searxng",
                         "message": "No SearXNG results. Check searxng.url in config or start the docker service."})
        return

    # 2. Single grounded LLM synthesis.
    try:
        answer, sources = info_synth.synthesize(query, hits)
        grounded, unsourced = info_synth.check_grounded(answer, hits)
        if not grounded:
            log.info("info_synth unsourced tokens: %s", unsourced[:5])
        yield ("answer", {"text": answer, "grounded": grounded, "unsourced": unsourced[:5]})
        yield ("sources", sources)
    except Exception as e:
        yield ("error", {"stage": "info_synth", "message": str(e)})
        return

    resp = SearchResponse(
        intent=intent,
        location=None,
        results=[],
        answer=answer,
        sources=sources,
        elapsed_ms=int((time.perf_counter() - t0) * 1000),
    )
    store.update(sess, query, intent, [])
    yield ("done", resp)


def _continue_discover(query: str, user_ip: str | None, sess: Session, intent,
                       settings: UserSettings) -> Iterator[tuple[str, object]]:
    """Tail of the discover pipeline — after intent parsing."""
    t0 = time.perf_counter()
    store = get_store()

    try:
        loc_query = intent.location or ""
        if not loc_query and intent.country:
            loc_query = intent.country
        if not loc_query:
            loc_query = "near_me"
        geo = location_resolver.resolve(loc_query, intent.radius_km, user_ip)
        yield ("location", geo)
    except Exception as e:
        yield ("error", {"stage": "location", "message": str(e)})
        return

    try:
        raw = search_agent.search(geo, intent.category, intent.count)
        yield ("candidates", raw)
    except Exception as e:
        yield ("error", {"stage": "search", "message": str(e)})
        return

    if not raw:
        yield ("error", {"stage": "search",
                         "message": f"No businesses found for {intent.category!r} near {geo.label!r}"})
        return

    # Ranking-disabled shortcut: skip aggregator + scorer + summarizer for raw speed.
    if not settings.ranking_enabled:
        log.info("ranking disabled — returning raw candidates")
        resp = SearchResponse(
            intent=intent,
            location=geo,
            results=raw[: intent.count],
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )
        store.update(sess, query, intent, raw[: intent.count])
        yield ("ranked", raw[: intent.count])
        for r in raw[: intent.count]:
            yield ("result", r)
        yield ("done", resp)
        return

    try:
        candidates = raw[: intent.count]
        if get_config().get("categorizer", {}).get("enabled", False):
            with ThreadPoolExecutor(max_workers=min(3, len(candidates))) as pool:
                candidates = list(pool.map(categorizer.tag_inplace, candidates))
        enriched = review_aggregator.aggregate(candidates)
        yield ("enriched", enriched)
    except Exception as e:
        yield ("error", {"stage": "review_aggregator", "message": str(e)})
        return

    try:
        if get_config().get("semantic", {}).get("enabled", False):
            enriched = semantic.annotate(enriched, query)
        ranked = scorer.rank(enriched, intent)
        yield ("ranked", ranked)
    except Exception as e:
        yield ("error", {"stage": "scorer", "message": str(e)})
        return

    try:
        final = summarizer.summarize_all(ranked)
        for r in final:
            yield ("result", r)
    except Exception as e:
        yield ("error", {"stage": "summarizer", "message": str(e)})
        return

    resp = SearchResponse(
        intent=intent,
        location=geo,
        results=final,
        elapsed_ms=int((time.perf_counter() - t0) * 1000),
    )
    store.update(sess, query, intent, final)
    yield ("done", resp)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "what is React"
    resp = run(q)
    print(resp.model_dump_json(indent=2))
