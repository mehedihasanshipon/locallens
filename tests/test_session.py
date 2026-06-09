"""Stretch #1 — session store unit tests."""
from __future__ import annotations

import time

from app.schemas import Intent
from app.session import SESSION_TTL_SECONDS, Session, SessionStore


def _intent() -> Intent:
    return Intent(category="cafe", count=3, location="Austin",
                  radius_km=5.0, sort_by="rating", filters=[])


def test_get_or_create_with_none_makes_new():
    store = SessionStore()
    s = store.get_or_create(None)
    assert s.id
    assert s.last_intent is None


def test_get_or_create_with_unknown_id_makes_new():
    store = SessionStore()
    s = store.get_or_create("nonexistent")
    assert s.id != "nonexistent"


def test_existing_id_returns_same_session():
    store = SessionStore()
    a = store.get_or_create(None)
    b = store.get_or_create(a.id)
    assert a is b


def test_update_persists_intent_and_results():
    store = SessionStore()
    s = store.get_or_create(None)
    store.update(s, "best cafes", _intent(), [])
    again = store.get_or_create(s.id)
    assert again.last_intent is not None
    assert again.last_intent.category == "cafe"
    assert again.last_query == "best cafes"


def test_expired_sessions_garbage_collected():
    store = SessionStore()
    s = store.get_or_create(None)
    # Manually expire
    s.updated_at = time.time() - SESSION_TTL_SECONDS - 100
    # New get_or_create triggers GC
    fresh = store.get_or_create(None)
    assert fresh.id != s.id
    # Old session no longer retrievable
    revived = store.get_or_create(s.id)
    assert revived.id != s.id


def test_touch_updates_timestamp():
    s = Session()
    old = s.updated_at
    time.sleep(0.01)
    s.touch()
    assert s.updated_at > old
