"""In-memory session store for conversational context.

Production would use Redis or Postgres. For a learning project, dict keyed
by session_id is enough and survives until the FastAPI process restarts.

Each session keeps: last Intent, last ranked results. The intent parser uses
prior intent to resolve follow-up queries like "cheaper ones" or "open now".
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from app.schemas import BusinessListing, Intent

SESSION_TTL_SECONDS = 3600  # 1 hour


@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    last_query: str = ""
    last_intent: Intent | None = None
    last_results: list[BusinessListing] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)

    def touch(self) -> None:
        self.updated_at = time.time()


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def _gc(self) -> None:
        cutoff = time.time() - SESSION_TTL_SECONDS
        for sid in [s for s, sess in self._sessions.items() if sess.updated_at < cutoff]:
            del self._sessions[sid]

    def get_or_create(self, session_id: str | None) -> Session:
        self._gc()
        if session_id and session_id in self._sessions:
            sess = self._sessions[session_id]
            sess.touch()
            return sess
        sess = Session()
        self._sessions[sess.id] = sess
        return sess

    def update(self, sess: Session, query: str, intent: Intent,
               results: list[BusinessListing]) -> None:
        sess.last_query = query
        sess.last_intent = intent
        sess.last_results = results
        sess.touch()


_GLOBAL_STORE = SessionStore()


def get_store() -> SessionStore:
    return _GLOBAL_STORE
