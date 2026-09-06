"""Connector route tests — direct function calls, no live external APIs.

Regression coverage for the github_sync() file_type crash: every chunk
written via upsert_chunks() must carry a "file_type" key (turbovec_store
accesses chunk["file_type"] directly, not via .get()), and github_sync()
was the one call site that never set it.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

import app.db.turbovec_store as tvs
from app.api.connector_routes import github_sync, GitHubSyncRequest
from app.retrieval.searcher import clear_bm25_corpus


@pytest.fixture(autouse=True)
def reset_store(monkeypatch, tmp_path):
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    monkeypatch.setattr(tvs.settings, "indices_dir", str(tmp_path))
    monkeypatch.setattr(tvs.settings, "embedding_model", "all-MiniLM-L6-v2")
    monkeypatch.setattr(tvs.settings, "github_token", "fake-token")
    clear_bm25_corpus()
    yield
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    clear_bm25_corpus()


def _fake_gh_chunks() -> list[dict]:
    return [{
        "content": "# Hello\n\nThis is the README.",
        "source": "github/owner/repo/README",
        "source_type": "authoritative",
        "metadata": {"repo": "owner/repo", "type": "readme"},
        "members": ["public"],
    }]


def test_github_sync_stores_chunks_with_file_type():
    with patch(
        "app.ingestion.github_connector.ingest", return_value=_fake_gh_chunks()
    ), patch(
        "app.ingestion.embedder.embed_texts",
        return_value=[[0.0] * 384],
    ):
        result = github_sync(GitHubSyncRequest(repos=["owner/repo"]))

    assert result["chunks_stored"] == 1
    entry = next(iter(tvs._payload_store.values()))
    assert entry["file_type"] == "github"


def test_github_sync_no_chunks_returns_ok():
    with patch("app.ingestion.github_connector.ingest", return_value=[]):
        result = github_sync(GitHubSyncRequest(repos=["owner/repo"]))

    assert result == {"status": "ok", "chunks_stored": 0, "repos": ["owner/repo"]}
