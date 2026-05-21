"""
RBAC permissions tests.

Unit tests exercise get_allowed_chunk_ids logic against a controlled payload
store; integration tests ingest Slack + document chunks and confirm that
hybrid_search honours the allowlist.
"""

from __future__ import annotations

import numpy as np
import pytest

import app.db.turbovec_store as tvs
import app.retrieval.searcher as srch
from app.auth.permissions import get_allowed_chunk_ids
from app.ingestion.file_connector import stable_chunk_id
from app.retrieval.searcher import clear_bm25_corpus, hybrid_search


# ── Fixtures ──────────────────────────────────────────────────────────────────

CHANNEL_ID = "C_RBAC001"
CHANNEL_NAME = "private-eng"
MEMBER_A = "U_ALICE"
MEMBER_B = "U_BOB"
OUTSIDER = "U_OSCAR"


def _vec(seed: int, dim: int = 384) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


@pytest.fixture(autouse=True)
def reset_stores(monkeypatch, tmp_path):
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    monkeypatch.setattr(tvs.settings, "indices_dir", str(tmp_path))
    monkeypatch.setattr(tvs.settings, "embedding_model", "all-MiniLM-L6-v2")
    clear_bm25_corpus()
    yield
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    clear_bm25_corpus()


def _store_slack_chunk(chunk_index: int, members: list[str]) -> int:
    """Insert a single Slack chunk and return its integer chunk ID."""
    source = f"slack/{CHANNEL_NAME}/ts_{chunk_index}"
    cid = int(stable_chunk_id(source, chunk_index))
    tvs._payload_store[cid] = {
        "text": f"slack message {chunk_index}",
        "source": source,
        "chunk_index": chunk_index,
        "file_type": "md",
        "source_type": "slack",
        "slack_meta": {
            "channel_id": CHANNEL_ID,
            "channel": CHANNEL_NAME,
            "members": members,
        },
    }
    tvs._source_to_ids.setdefault(source, set()).add(cid)
    return cid


def _store_doc_chunk(chunk_index: int = 0) -> int:
    """Insert a non-Slack document chunk and return its integer chunk ID."""
    source = f"document/doc_{chunk_index}.md"
    cid = int(stable_chunk_id(source, chunk_index))
    tvs._payload_store[cid] = {
        "text": f"document content {chunk_index}",
        "source": source,
        "chunk_index": chunk_index,
        "file_type": "md",
        "source_type": "document",
    }
    tvs._source_to_ids.setdefault(source, set()).add(cid)
    return cid


# ── Unit: unauthenticated requests ────────────────────────────────────────────

def test_none_user_allow_policy_returns_unrestricted(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "allow")
    result = get_allowed_chunk_ids(None)
    assert result is None, "allow policy + no user_id should return None (unrestricted)"


def test_none_user_deny_policy_returns_empty_set(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    result = get_allowed_chunk_ids(None)
    assert result == set(), "deny policy + no user_id should return empty set"


def test_empty_string_user_treated_as_unauthenticated_allow(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "allow")
    result = get_allowed_chunk_ids("")
    assert result is None


# ── Unit: Slack chunk membership ──────────────────────────────────────────────

def test_user_in_channel_sees_slack_chunk(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    cid = _store_slack_chunk(0, members=[MEMBER_A, MEMBER_B])
    result = get_allowed_chunk_ids(MEMBER_A)
    assert cid in result


def test_user_not_in_channel_excluded_from_slack_chunk(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _store_slack_chunk(0, members=[MEMBER_A, MEMBER_B])
    result = get_allowed_chunk_ids(OUTSIDER)
    assert len(result) == 0, "Outsider should see no chunks when policy=deny and only Slack content"


def test_user_not_in_channel_with_allow_policy_sees_no_slack(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "allow")
    cid = _store_slack_chunk(0, members=[MEMBER_A])
    doc_cid = _store_doc_chunk(0)
    result = get_allowed_chunk_ids(OUTSIDER)
    assert cid not in result, "Slack chunk should be blocked for outsider regardless of policy"
    assert doc_cid in result, "Document chunk should be allowed under allow policy"


# ── Unit: non-Slack chunks by policy ─────────────────────────────────────────

def test_doc_chunk_allow_policy_included(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "allow")
    cid = _store_doc_chunk(0)
    result = get_allowed_chunk_ids(MEMBER_A)
    assert cid in result


def test_doc_chunk_deny_policy_excluded(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _store_doc_chunk(0)
    result = get_allowed_chunk_ids(MEMBER_A)
    assert len(result) == 0


# ── Unit: two users have different allowlists ─────────────────────────────────

def test_two_users_get_different_allowlists(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    # channel_a: only MEMBER_A; channel_b: only MEMBER_B
    cid_a = _store_slack_chunk(0, members=[MEMBER_A])
    cid_b = _store_slack_chunk(1, members=[MEMBER_B])

    al_a = get_allowed_chunk_ids(MEMBER_A)
    al_b = get_allowed_chunk_ids(MEMBER_B)

    assert cid_a in al_a and cid_b not in al_a
    assert cid_b in al_b and cid_a not in al_b


# ── Integration: hybrid_search respects allowlist ────────────────────────────

def _ingest_chunks_for_search(monkeypatch, tmp_path):
    """Ingest two Slack chunks (member_a only) + one doc chunk via turbovec."""
    monkeypatch.setattr(srch, "embed_query", lambda q: _vec(0))

    from app.ingestion.file_connector import stable_chunk_id as scid

    chunks = []
    for i in range(2):
        source = f"slack/{CHANNEL_NAME}/ts_{i}"
        cid = int(scid(source, i))
        chunks.append({
            "id": cid,
            "vector": _vec(i + 1),
            "text": f"rbac-sentinel-slack message {i}",
            "source": source,
            "chunk_index": i,
            "file_type": "md",
            "source_type": "slack",
            "slack_meta": {
                "channel_id": CHANNEL_ID,
                "channel": CHANNEL_NAME,
                "members": [MEMBER_A],
            },
        })

    doc_source = "document/rbac_doc.md"
    doc_cid = int(scid(doc_source, 0))
    chunks.append({
        "id": doc_cid,
        "vector": _vec(10),
        "text": "rbac-sentinel-document content",
        "source": doc_source,
        "chunk_index": 0,
        "file_type": "md",
        "source_type": "document",
    })

    tvs.upsert_chunks(chunks)
    srch.update_bm25_corpus([
        {"text": c["text"], "source": c["source"], "chunk_index": c["chunk_index"],
         "source_type": c["source_type"]}
        for c in chunks
    ])
    return chunks


def test_member_sees_slack_results(monkeypatch, tmp_path):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _ingest_chunks_for_search(monkeypatch, tmp_path)

    allowlist = get_allowed_chunk_ids(MEMBER_A)
    results = hybrid_search("rbac-sentinel-slack", top_k=5, allowlist=allowlist)
    sources = [r["source"] for r in results]
    assert any("slack/" in s for s in sources), (
        f"MEMBER_A should see Slack content. Got sources: {sources}"
    )


def test_outsider_sees_zero_results_deny_policy(monkeypatch, tmp_path):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _ingest_chunks_for_search(monkeypatch, tmp_path)

    allowlist = get_allowed_chunk_ids(OUTSIDER)
    assert allowlist == set()
    results = hybrid_search("rbac-sentinel", top_k=5, allowlist=allowlist)
    assert results == [], f"Outsider with empty allowlist should get zero results. Got: {results}"


def test_allow_policy_user_sees_doc_not_others_slack(monkeypatch, tmp_path):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "allow")
    _ingest_chunks_for_search(monkeypatch, tmp_path)

    # OUTSIDER is not in the Slack channel but policy=allow, so sees documents
    allowlist = get_allowed_chunk_ids(OUTSIDER)
    assert allowlist is not None
    # Doc chunk should be in the allowlist
    from app.ingestion.file_connector import stable_chunk_id as scid
    doc_cid = int(scid("document/rbac_doc.md", 0))
    assert doc_cid in allowlist
    # Slack chunks should NOT be in the allowlist
    for i in range(2):
        slack_cid = int(scid(f"slack/{CHANNEL_NAME}/ts_{i}", i))
        assert slack_cid not in allowlist, (
            f"OUTSIDER should not see Slack chunk {slack_cid}"
        )
