"""Rate limiting tests.

Uses unique X-Forwarded-For IPs per test so counters never bleed across tests
(the limits storage key is per-IP, so different IPs get independent counters).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api.limiter import limiter
from app.main import app


# Each test gets a unique fake IP so storage counters don't accumulate across tests.
_IP = {
    "allow_normal": "10.0.10.1",
    "block_excess": "10.0.10.2",
    "health_no_limit": "10.0.10.3",
    "format": "10.0.10.4",
}


@pytest.fixture(autouse=True)
def reset_limiter():
    """Reset in-memory rate limit counters before every test."""
    limiter.reset()
    yield
    limiter.reset()


@pytest.fixture()
def client():
    return TestClient(app)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_ask_rate_limit_allows_normal_use(client):
    """5 requests well under the 20/minute default — all succeed (non-429)."""
    mock_result = {"answer": "ok", "citations": [], "confidence": 0.9}
    with patch("app.api.routes.run_pipeline", new_callable=AsyncMock, return_value=mock_result):
        for i in range(5):
            r = client.post(
                "/api/v1/ask",
                json={"query": "test question"},
                headers={"X-Forwarded-For": _IP["allow_normal"]},
            )
            assert r.status_code != 429, f"Request {i+1} was unexpectedly rate-limited"


def test_ask_rate_limit_blocks_excess(client, monkeypatch):
    """4th request exceeds the 3/minute override → 429."""
    from app.config import settings as app_settings
    monkeypatch.setattr(app_settings, "rate_limit_ask", "3/minute")

    mock_result = {"answer": "ok", "citations": [], "confidence": 0.9}
    with patch("app.api.routes.run_pipeline", new_callable=AsyncMock, return_value=mock_result):
        statuses = []
        for _ in range(4):
            r = client.post(
                "/api/v1/ask",
                json={"query": "test question"},
                headers={"X-Forwarded-For": _IP["block_excess"]},
            )
            statuses.append(r.status_code)

    assert statuses[-1] == 429, f"Expected 429 on 4th request, got {statuses[-1]}"
    # First 3 must have succeeded
    for i, code in enumerate(statuses[:3]):
        assert code != 429, f"Request {i+1} should not be rate-limited"


def test_health_endpoint_not_rate_limited(client):
    """50 rapid requests to GET /health — never 429."""
    for i in range(50):
        r = client.get("/health", headers={"X-Forwarded-For": _IP["health_no_limit"]})
        assert r.status_code == 200, f"Request {i+1} returned {r.status_code}"


def test_rate_limit_response_format(client, monkeypatch):
    """Triggered 429 contains 'error' key and correct status code."""
    from app.config import settings as app_settings
    monkeypatch.setattr(app_settings, "rate_limit_ask", "1/minute")

    mock_result = {"answer": "ok", "citations": [], "confidence": 0.9}
    with patch("app.api.routes.run_pipeline", new_callable=AsyncMock, return_value=mock_result):
        # First request — passes
        client.post(
            "/api/v1/ask",
            json={"query": "test"},
            headers={"X-Forwarded-For": _IP["format"]},
        )
        # Second request — exceeds limit
        r = client.post(
            "/api/v1/ask",
            json={"query": "test"},
            headers={"X-Forwarded-For": _IP["format"]},
        )

    assert r.status_code == 429
    body = r.json()
    assert "error" in body, f"Expected 'error' key in 429 body, got: {body}"
