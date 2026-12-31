"""Tests of real HTTP monitoring metrics."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.metrics import install_metrics


def make_app() -> FastAPI:
    app = FastAPI()
    install_metrics(app)

    @app.get("/items/{item_id}")
    def item(item_id: str):
        return {"item": item_id}

    @app.post("/predict/xg")
    def predict():
        return {"prediction": 0.3}

    @app.get("/error")
    def error():
        raise RuntimeError("test failure")

    return app


def test_request_metrics_with_bounded_route_labels():
    with TestClient(make_app()) as client:
        assert client.get("/items/private-id-123").status_code == 200
        assert client.get("/items/private-id-456").status_code == 200
        assert client.post("/predict/xg").status_code == 200

        result = client.get("/metrics")
        body = result.text

        assert result.status_code == 200
        assert "football_http_requests_total" in body
        assert "football_http_request_duration_seconds_bucket" in body
        assert 'route="/items/{item_id}"' in body
        assert 'route="/predict/xg"' in body
        assert "private-id-123" not in body
        assert "private-id-456" not in body
        assert 'route="/metrics"' not in body


def test_http_errors_and_unknown_method():
    with TestClient(make_app(), raise_server_exceptions=False) as client:
        assert client.get("/does-not-exist").status_code == 404
        assert client.get("/error").status_code == 500
        client.request("PROPFIND", "/items/123")

        body = client.get("/metrics").text

        assert 'status="404"' in body
        assert 'status="500"' in body
        assert 'method="OTHER"' in body
        assert 'route="unmatched"' in body


def test_metrics_endpoint_hidden_from_openapi():
    app = make_app()
    assert "/metrics" not in app.openapi()["paths"]
