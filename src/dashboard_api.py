"""Internal FastAPI endpoint used by the Streamlit HTTP mode."""

from __future__ import annotations

import os
from urllib.parse import urlsplit


def api_base_url() -> str:
    """Accept an explicit HTTP(S) service URL; reject credentials and path surprises."""
    value = os.environ.get("FOOTBALL_AI_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
        raise ValueError("FOOTBALL_AI_API_BASE_URL must be an HTTP(S) origin without credentials")
    if parts.path or parts.query or parts.fragment:
        raise ValueError("FOOTBALL_AI_API_BASE_URL must not contain a path, query or fragment")
    return value
