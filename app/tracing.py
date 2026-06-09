"""Optional Langfuse tracing wrapper.

If LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY are in env, decorate pipeline stages
with `@observe`. Otherwise no-op so the project still runs offline / without an account.

Setup (optional):
1. Sign up at https://cloud.langfuse.com (free tier, no card)
2. Project Settings → API keys → copy public + secret
3. Paste into .env:
     LANGFUSE_PUBLIC_KEY=pk-lf-...
     LANGFUSE_SECRET_KEY=sk-lf-...
     LANGFUSE_HOST=https://cloud.langfuse.com
4. Restart the app. Traces appear in the Langfuse dashboard.
"""
from __future__ import annotations

import logging
import os
from typing import Callable, TypeVar

log = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable)

_LANGFUSE_ENABLED = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def observe(name: str | None = None) -> Callable[[F], F]:
    """Decorate a function so its calls show up in Langfuse. No-ops when keys absent."""
    if not _LANGFUSE_ENABLED:
        def passthrough(fn: F) -> F:
            return fn
        return passthrough

    try:
        from langfuse import observe as _lf_observe  # type: ignore[import-not-found]
    except ImportError:
        log.warning("langfuse package missing; tracing disabled")
        def passthrough(fn: F) -> F:
            return fn
        return passthrough

    return _lf_observe(name=name) if name else _lf_observe()  # type: ignore[return-value]


def is_enabled() -> bool:
    return _LANGFUSE_ENABLED
