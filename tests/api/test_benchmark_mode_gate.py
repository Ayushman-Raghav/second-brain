"""benchmark_mode skips the Evaluator, so /ask must refuse it unless the
server runs with DEMO_MODE (the benchmark setup)."""
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api.limiter import limiter
from app.config import settings
from app.main import app


@pytest.fixture(autouse=True)
def reset_limiter():
    limiter.reset()
    yield
    limiter.reset()


@pytest.fixture()
def client():
    return TestClient(app)


def test_benchmark_mode_refused_without_demo_mode(client, monkeypatch):
    monkeypatch.setattr(settings, "demo_mode", False)
    pipeline = AsyncMock(return_value={"answer": "x"})
    with patch("app.api.routes.run_pipeline", pipeline):
        r = client.post("/api/v1/ask", json={"query": "q", "benchmark_mode": True},
                        headers={"X-Forwarded-For": "10.0.20.1"})
    assert r.status_code == 403
    pipeline.assert_not_awaited()


def test_benchmark_mode_allowed_with_demo_mode(client, monkeypatch):
    monkeypatch.setattr(settings, "demo_mode", True)
    pipeline = AsyncMock(return_value={"answer": "x"})
    with patch("app.api.routes.run_pipeline", pipeline):
        r = client.post("/api/v1/ask", json={"query": "q", "benchmark_mode": True},
                        headers={"X-Forwarded-For": "10.0.20.2"})
    assert r.status_code == 200
    assert pipeline.await_args.kwargs["benchmark_mode"] is True


def test_normal_ask_unaffected_without_demo_mode(client, monkeypatch):
    monkeypatch.setattr(settings, "demo_mode", False)
    pipeline = AsyncMock(return_value={"answer": "x"})
    with patch("app.api.routes.run_pipeline", pipeline):
        r = client.post("/api/v1/ask", json={"query": "q"},
                        headers={"X-Forwarded-For": "10.0.20.3"})
    assert r.status_code == 200
    assert pipeline.await_args.kwargs["benchmark_mode"] is False
