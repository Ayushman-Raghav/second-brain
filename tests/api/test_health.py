"""Health endpoint tests.

All tests use TestClient (synchronous). The health endpoints have no external
dependencies by design, so mocking is minimal.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def client():
    """TestClient without lifespan — sets up app.state manually."""
    # Provide a minimal ingestion queue so /health/ready can inspect it.
    mock_queue = MagicMock()
    mock_queue.size.return_value = 0
    app.state.ingestion_queue = mock_queue
    return TestClient(app)


# ---------------------------------------------------------------------------
# Liveness tests
# ---------------------------------------------------------------------------

def test_liveness_returns_200(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "timestamp" in body


def test_liveness_is_fast(client):
    for _ in range(10):
        t0 = time.monotonic()
        response = client.get("/health")
        elapsed_ms = (time.monotonic() - t0) * 1000
        assert response.status_code == 200
        assert elapsed_ms < 100, f"Liveness took {elapsed_ms:.1f}ms — expected <100ms"


# ---------------------------------------------------------------------------
# Readiness tests
# ---------------------------------------------------------------------------

def test_readiness_returns_200_when_healthy(client):
    """All checks pass → 200 ready."""
    mock_index = MagicMock()
    mock_index.__len__ = lambda self: 10

    with patch("app.api.health.get_index", return_value=mock_index):
        with patch("app.api.health.embed_texts", return_value=[[0.1] * 768]):
            with patch("app.api.health.settings") as mock_settings:
                mock_settings.embedding_model = "BAAI/bge-base-en-v1.5"
                mock_settings.ingestion_queue_maxsize = 200
                mock_settings.health_queue_warn_threshold = 0.95
                mock_settings.groq_api_key = "sk-test-key"

                response = client.get("/health/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"


def test_readiness_returns_503_when_degraded(client):
    """turbovec error → 503 degraded."""
    with patch("app.api.health.get_index", side_effect=Exception("index unavailable")):
        response = client.get("/health/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["checks"]["turbovec"] == "error"


def test_readiness_has_all_check_keys(client):
    """Response always contains the four component keys."""
    response = client.get("/health/ready")
    body = response.json()
    assert "checks" in body
    checks = body["checks"]
    for key in ("turbovec", "embedder", "ingestion_queue", "groq"):
        assert key in checks, f"Missing check key: {key}"
