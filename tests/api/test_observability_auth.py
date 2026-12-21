"""/observability/* returns every user's queries and answers, so it must
fail closed without a configured key and reject wrong keys."""
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

PATHS = ["/api/v1/observability/traces", "/api/v1/observability/stats"]


@pytest.fixture()
def client():
    return TestClient(app)


@pytest.mark.parametrize("path", PATHS)
def test_disabled_when_no_key_configured(client, monkeypatch, path):
    monkeypatch.setattr(settings, "observability_api_key", "")
    r = client.get(path, headers={"X-Observability-Key": ""})
    assert r.status_code == 403


@pytest.mark.parametrize("path", PATHS)
def test_rejects_missing_key(client, monkeypatch, path):
    monkeypatch.setattr(settings, "observability_api_key", "s3cret")
    assert client.get(path).status_code == 401


@pytest.mark.parametrize("path", PATHS)
def test_rejects_wrong_key(client, monkeypatch, path):
    monkeypatch.setattr(settings, "observability_api_key", "s3cret")
    r = client.get(path, headers={"X-Observability-Key": "nope"})
    assert r.status_code == 401


@pytest.mark.parametrize("path", PATHS)
def test_accepts_correct_key(client, monkeypatch, path):
    monkeypatch.setattr(settings, "observability_api_key", "s3cret")
    r = client.get(path, headers={"X-Observability-Key": "s3cret"})
    assert r.status_code == 200
