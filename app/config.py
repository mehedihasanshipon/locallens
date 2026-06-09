"""Load config.yaml once at import time. Cheap singleton."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache(maxsize=1)
def get_config() -> dict:
    path = Path(__file__).parent / "config.yaml"
    with path.open() as f:
        return yaml.safe_load(f)
