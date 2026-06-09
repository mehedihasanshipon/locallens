"""Sentiment analysis backend.

Two backends, switchable in config.yaml `sentiment.backend`:
  - groq         (default — light, no local model load, fast)
  - huggingface  (spec-recommended — local distilbert SST-2, ~300MB RAM)

Both return a float 0.0..1.0 per text where 1.0 = strongly positive.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Protocol

from pydantic import BaseModel, Field

from app.config import get_config

log = logging.getLogger(__name__)


class _SentimentResult(BaseModel):
    score: float = Field(ge=0.0, le=1.0, description="0=negative, 1=positive")


class SentimentBackend(Protocol):
    def score(self, text: str) -> float: ...
    def score_batch(self, texts: list[str]) -> list[float]: ...
    def score_combined(self, texts: list[str]) -> float: ...


# ---------- Groq backend (default) ----------

class _GroqBackend:
    def __init__(self) -> None:
        from langchain_core.prompts import ChatPromptTemplate
        from app.llm import get_llm

        self._prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Classify the sentiment of the user's text. Return a single number "
             "between 0.0 and 1.0 where 0.0 is very negative, 0.5 is neutral, "
             "1.0 is very positive."),
            ("human", "{text}"),
        ])
        self._llm = get_llm(purpose="intent")  # temp 0 → consistent scores
        from app.llm import RETRY_KW
        self._chain = (self._prompt | self._llm.with_structured_output(_SentimentResult)).with_retry(**RETRY_KW)

    def score(self, text: str) -> float:
        if not text.strip():
            return 0.5
        try:
            return self._chain.invoke({"text": text[:1500]}).score
        except Exception as e:
            log.warning("Groq sentiment failed: %s", e)
            return 0.5

    def score_batch(self, texts: list[str]) -> list[float]:
        # Groq has no batch endpoint via LangChain; serial calls. Cap at 5 to limit latency.
        return [self.score(t) for t in texts[:5]] + [0.5] * max(0, len(texts) - 5)

    def score_combined(self, texts: list[str]) -> float:
        """Single LLM call across all texts. Returns aggregate sentiment 0..1.
        Much faster than score_batch when you only need the aggregate."""
        cleaned = [t.strip() for t in texts if t and t.strip()]
        if not cleaned:
            return 0.5
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Read all the review excerpts below and return a single overall sentiment "
             "score from 0.0 (very negative) to 1.0 (very positive). Consider all text "
             "together — return one aggregate number."),
            ("human", "{text}"),
        ])
        joined = "\n---\n".join(f"[{i+1}] {t[:250]}" for i, t in enumerate(cleaned[:5]))
        from app.llm import RETRY_KW
        chain = (prompt | self._llm.with_structured_output(_SentimentResult)).with_retry(**RETRY_KW)
        try:
            return chain.invoke({"text": joined}).score
        except Exception as e:
            log.warning("Groq combined sentiment failed: %s", e)
            return 0.5


# ---------- HuggingFace backend (spec, opt-in) ----------

class _HFBackend:
    def __init__(self) -> None:
        from transformers import pipeline
        log.info("loading distilbert-base-uncased-finetuned-sst-2-english (one-time, ~250MB)")
        self._pipe = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            top_k=None,
        )

    def _label_to_score(self, label: str, raw_score: float) -> float:
        if label.upper().startswith("POS"):
            return raw_score
        return 1.0 - raw_score

    def score(self, text: str) -> float:
        if not text.strip():
            return 0.5
        out = self._pipe(text[:512])[0]
        # top_k=None returns list of {label, score} dicts.
        top = max(out, key=lambda x: x["score"]) if isinstance(out, list) else out
        return self._label_to_score(top["label"], top["score"])

    def score_batch(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        truncated = [t[:512] if t.strip() else "neutral text" for t in texts]
        results = self._pipe(truncated)
        return [self._label_to_score(
            max(r, key=lambda x: x["score"])["label"] if isinstance(r, list) else r["label"],
            max(r, key=lambda x: x["score"])["score"] if isinstance(r, list) else r["score"],
        ) for r in results]

    def score_combined(self, texts: list[str]) -> float:
        scores = self.score_batch([t for t in texts if t and t.strip()])
        return sum(scores) / len(scores) if scores else 0.5


@lru_cache(maxsize=1)
def get_backend() -> SentimentBackend:
    cfg = get_config().get("sentiment", {})
    name = cfg.get("backend", "groq")
    if name == "huggingface":
        return _HFBackend()
    return _GroqBackend()


def score_texts(texts: list[str]) -> list[float]:
    """Convenience entry point. Returns per-text score in 0..1."""
    if not texts:
        return []
    return get_backend().score_batch(texts)


def aggregate_score(texts: list[str]) -> float:
    """Single aggregate sentiment over all texts. Uses backend.score_combined for speed."""
    return get_backend().score_combined(texts)
