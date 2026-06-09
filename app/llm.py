"""LLM client factory. Switch Ollama↔Groq via config.yaml.

This is the only place LLM clients are constructed. Every agent imports get_llm().
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

from app.config import get_config

# Load .env from project root on first import.
load_dotenv(Path(__file__).parent.parent / ".env")


def get_llm(*, purpose: str = "intent") -> BaseChatModel:
    """purpose: 'intent' (temp 0) or 'summary' (temp 0.2)."""
    cfg = get_config()["llm"]
    temp = cfg["temperature_intent"] if purpose == "intent" else cfg["temperature_summary"]

    if cfg["primary"] == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=cfg["ollama_model"],
            base_url=cfg["ollama_base_url"],
            temperature=temp,
        )
    if cfg["primary"] == "groq":
        from langchain_groq import ChatGroq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY missing in env")
        return ChatGroq(model=cfg["groq_model"], temperature=temp, api_key=api_key)

    raise ValueError(f"unknown llm.primary: {cfg['primary']}")


# Retry config used at call sites: chain.with_retry(**RETRY_KW).invoke(...)
# Lower attempt count so a TPM-exhausted Groq free tier fails fast instead of stalling
# users with 30+ seconds of backoff waiting. Users see error → can retry manually.
RETRY_KW = {"stop_after_attempt": 3, "wait_exponential_jitter": True}
