"""Runtime user settings.

Per-session overrides on top of config.yaml. Used by API + pipeline to swap
LLM provider, toggle ranking, change SearXNG instance, etc., without restart.

For the agent: keep persistence trivial (in-memory dict keyed by session_id).
Frontend stores authoritative copy in localStorage so refresh keeps state.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

LLMProvider = Literal["groq", "ollama"]
PipelineMode = Literal["info", "discover", "auto"]


class UserSettings(BaseModel):
    """All user-tunable runtime knobs.

    None means "use whatever's in config.yaml". The frontend sends a partial
    object on every search; the backend merges it over config for that request.
    """

    # LLM
    llm_provider: Optional[LLMProvider] = None
    llm_model: Optional[str] = Field(default=None,
        description="Groq model name (llama-3.1-8b-instant) or Ollama tag (llama3.2:3b)")
    ollama_base_url: Optional[str] = None

    # Pipeline mode
    mode: PipelineMode = Field(default="auto",
        description="info = fast Q&A only; discover = full ranked pipeline; auto = LLM picks")
    ranking_enabled: bool = Field(default=True,
        description="In discover mode, set false to skip scoring + summary (return raw candidates)")

    # Global query
    country: Optional[str] = Field(default=None,
        description="ISO code or country name. Biases SearXNG + Nominatim + sets default language")
    language: Optional[str] = Field(default=None,
        description="ISO 639-1 language code for SearXNG and prompts")

    # SearXNG
    searxng_url: Optional[str] = None

    # Optional features
    semantic_enabled: Optional[bool] = None
    categorizer_enabled: Optional[bool] = None


def merge_with_config(settings: UserSettings, base_config: dict) -> dict:
    """Return a copy of base_config with non-None settings fields applied."""
    cfg = {**base_config}
    if settings.llm_provider:
        cfg.setdefault("llm", {})["primary"] = settings.llm_provider
    if settings.llm_model:
        cfg.setdefault("llm", {})
        if (settings.llm_provider or cfg["llm"].get("primary")) == "groq":
            cfg["llm"]["groq_model"] = settings.llm_model
        else:
            cfg["llm"]["ollama_model"] = settings.llm_model
    if settings.ollama_base_url:
        cfg.setdefault("llm", {})["ollama_base_url"] = settings.ollama_base_url
    if settings.searxng_url:
        cfg.setdefault("searxng", {})["url"] = settings.searxng_url
    if settings.semantic_enabled is not None:
        cfg.setdefault("semantic", {})["enabled"] = settings.semantic_enabled
    if settings.categorizer_enabled is not None:
        cfg.setdefault("categorizer", {})["enabled"] = settings.categorizer_enabled
    return cfg


# In-memory per-session store. Production = Redis.
_SESSION_SETTINGS: dict[str, UserSettings] = {}


def get_for_session(session_id: str | None) -> UserSettings:
    if session_id and session_id in _SESSION_SETTINGS:
        return _SESSION_SETTINGS[session_id]
    return UserSettings()


def put_for_session(session_id: str, settings: UserSettings) -> None:
    _SESSION_SETTINGS[session_id] = settings
