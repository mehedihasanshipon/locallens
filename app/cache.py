"""Disk-backed cache wrapping diskcache. One shared instance across modules."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from diskcache import Cache

from app.config import get_config


@lru_cache(maxsize=1)
def get_cache() -> Cache:
    cfg = get_config()["cache"]
    path = Path(__file__).parent.parent / cfg["dir"]
    path.mkdir(exist_ok=True)
    return Cache(str(path))
