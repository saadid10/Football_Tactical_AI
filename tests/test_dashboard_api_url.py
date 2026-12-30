"""Configuration de l'URL FastAPI utilisée uniquement par le mode HTTP Streamlit."""

import pytest

from src.dashboard_api import api_base_url


def test_dashboard_api_uses_local_default(monkeypatch):
    monkeypatch.delenv("FOOTBALL_AI_API_BASE_URL", raising=False)
    assert api_base_url() == "http://127.0.0.1:8000"


def test_dashboard_api_uses_internal_docker_origin(monkeypatch):
    monkeypatch.setenv("FOOTBALL_AI_API_BASE_URL", "http://football-tactical-ai:8000/")
    assert api_base_url() == "http://football-tactical-ai:8000"


@pytest.mark.parametrize(
    "value",
    ["file:///etc/passwd", "http://user:pass@server:8000", "http://server:8000/path", "http://server/?x=1"],
)
def test_dashboard_api_rejects_non_origin_urls(monkeypatch, value):
    monkeypatch.setenv("FOOTBALL_AI_API_BASE_URL", value)
    with pytest.raises(ValueError):
        api_base_url()
