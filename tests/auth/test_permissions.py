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

NOTION_MEMBER_A = "notion-user-aaa"
NOTION_OUTSIDER = "notion-user-zzz"
GDRIVE_OWNER = 42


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


def _store_authoritative_chunk(chunk_index: int = 0) -> int:
    """Insert a globally-trusted chunk (e.g. system_facts.md) and return its id."""
    source = f"authoritative/doc_{chunk_index}.md"
    cid = int(stable_chunk_id(source, chunk_index))
    tvs._payload_store[cid] = {
        "text": f"authoritative content {chunk_index}",
        "source": source,
        "chunk_index": chunk_index,
        "file_type": "md",
        "source_type": "authoritative",
    }
    tvs._source_to_ids.setdefault(source, set()).add(cid)
    return cid


def _store_notion_chunk(chunk_index: int, members: list[str]) -> int:
    """Insert a single Notion chunk and return its integer chunk ID."""
    source = f"notion/page_{chunk_index}"
    cid = int(stable_chunk_id(source, chunk_index))
    tvs._payload_store[cid] = {
        "text": f"notion page {chunk_index}",
        "source": source,
        "chunk_index": chunk_index,
        "file_type": "md",
        "source_type": "notion",
        "notion_meta": {"page_id": f"page_{chunk_index}", "members": members},
    }
    tvs._source_to_ids.setdefault(source, set()).add(cid)
    return cid


def _store_notion_chunk_no_meta(chunk_index: int) -> int:
    """Insert a Notion chunk with NO notion_meta — simulates pre-fix content
    ingested before this connector's members were wired up."""
    source = f"notion/legacy_{chunk_index}"
    cid = int(stable_chunk_id(source, chunk_index))
    tvs._payload_store[cid] = {
        "text": f"legacy notion page {chunk_index}",
        "source": source,
        "chunk_index": chunk_index,
        "file_type": "md",
        "source_type": "notion",
    }
    tvs._source_to_ids.setdefault(source, set()).add(cid)
    return cid


def _store_gdrive_chunk(chunk_index: int, members: list[int]) -> int:
    """Insert a single Google Drive chunk and return its integer chunk ID."""
    source = f"gdrive/file_{chunk_index}"
    cid = int(stable_chunk_id(source, chunk_index))
    tvs._payload_store[cid] = {
        "text": f"gdrive file {chunk_index}",
        "source": source,
        "chunk_index": chunk_index,
        "file_type": "gdrive",
        "source_type": "gdrive",
        "gdrive_meta": {"file_id": f"file_{chunk_index}", "members": members},
    }
    tvs._source_to_ids.setdefault(source, set()).add(cid)
    return cid


def _store_github_chunk(chunk_index: int, members: list[str]) -> int:
    """Insert a single GitHub chunk and return its integer chunk ID."""
    source = f"github/repo_{chunk_index}"
    cid = int(stable_chunk_id(source, chunk_index))
    tvs._payload_store[cid] = {
        "text": f"github content {chunk_index}",
        "source": source,
        "chunk_index": chunk_index,
        "file_type": "github",
        "source_type": "github",
        "github_meta": {"repo": "acme/secret", "members": members},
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


# ── Unit: authoritative chunks bypass rbac_default_policy ───────────────────

def test_authoritative_chunk_authenticated_user_included_under_deny_policy(monkeypatch):
    """Globally-trusted content stays visible to any authenticated user even
    when rbac_default_policy=deny — this is the fix under test."""
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    cid = _store_authoritative_chunk(0)
    result = get_allowed_chunk_ids(MEMBER_A)
    assert cid in result, "authoritative chunk must be visible under deny policy"


def test_authoritative_chunk_anonymous_user_still_follows_deny_policy(monkeypatch):
    """The authoritative bypass only applies to authenticated requests —
    anonymous (user_id=None) still gets the plain policy treatment, since
    that branch returns before the per-chunk loop ever runs."""
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _store_authoritative_chunk(0)
    result = get_allowed_chunk_ids(None)
    assert result == set(), "anonymous user must not get the authoritative bypass"


# ── Unit: connector logic unchanged by the authoritative-bypass fix ─────────

def test_gdrive_admin_member_included_regression(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    cid = _store_gdrive_chunk(0, members=["admin"])
    result = get_allowed_chunk_ids("admin")
    assert cid in result, "connector membership check must be unaffected by the fix"


def test_gdrive_admin_not_member_excluded_regression(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _store_gdrive_chunk(0, members=[GDRIVE_OWNER])
    result = get_allowed_chunk_ids("admin")
    assert len(result) == 0, "connector membership check must be unaffected by the fix"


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


# ── Unit: Notion chunk membership ─────────────────────────────────────────────

def test_user_in_notion_members_sees_chunk(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    cid = _store_notion_chunk(0, members=[NOTION_MEMBER_A])
    result = get_allowed_chunk_ids(NOTION_MEMBER_A)
    assert cid in result


def test_user_not_in_notion_members_excluded(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _store_notion_chunk(0, members=[NOTION_MEMBER_A])
    result = get_allowed_chunk_ids(NOTION_OUTSIDER)
    assert len(result) == 0


# ── Unit: Google Drive chunk membership (int/str type mismatch) ─────────────

def test_gdrive_owner_sees_chunk_str_user_id_matches_int_member(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    cid = _store_gdrive_chunk(0, members=[GDRIVE_OWNER])
    result = get_allowed_chunk_ids(str(GDRIVE_OWNER))
    assert cid in result, (
        "user_id (str) should match a members list stored as int via the "
        "explicit str() cast in get_allowed_chunk_ids"
    )


def test_gdrive_non_owner_excluded(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _store_gdrive_chunk(0, members=[GDRIVE_OWNER])
    result = get_allowed_chunk_ids("99")
    assert len(result) == 0


# ── Unit: GitHub intentionally falls through to rbac_default_policy ─────────

def test_github_chunk_ignored_by_membership_check_allow_policy(monkeypatch):
    """GitHub's members encode repo-scope ("github:{owner}/{repo}"), not a
    list of individual users — checking user_id against it would be
    semantically meaningless. This asserts the fallthrough is intentional:
    even a user_id that happens to equal the stored scope string is not
    treated as membership, only rbac_default_policy decides visibility."""
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "allow")
    cid = _store_github_chunk(0, members=["github:acme/secret"])
    result = get_allowed_chunk_ids("github:acme/secret")
    assert cid in result, "allow policy includes it — not because of membership"


def test_github_chunk_denied_under_deny_policy_despite_matching_string(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _store_github_chunk(0, members=["github:acme/secret"])
    result = get_allowed_chunk_ids("github:acme/secret")
    assert len(result) == 0, (
        "GitHub membership is never checked directly — deny policy blocks it "
        "even though user_id happens to equal the stored scope string"
    )


# ── Unit: pre-fix content with no meta key degrades to policy ───────────────

def test_recognized_source_type_without_meta_defers_to_allow_policy(monkeypatch):
    """Simulates a Notion chunk ingested before this fix shipped: source_type
    is already 'notion' but notion_meta was never captured. Must not error,
    and must fall through to rbac_default_policy rather than hard-deny."""
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "allow")
    cid = _store_notion_chunk_no_meta(0)
    result = get_allowed_chunk_ids(NOTION_OUTSIDER)
    assert cid in result, "missing meta should defer to policy, not hard-deny"


def test_recognized_source_type_without_meta_defers_to_deny_policy(monkeypatch):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _store_notion_chunk_no_meta(0)
    result = get_allowed_chunk_ids(NOTION_OUTSIDER)
    assert len(result) == 0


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


# ── Integration: hybrid_search respects Notion/GDrive allowlist ─────────────

def _ingest_notion_gdrive_chunks_for_search(monkeypatch, tmp_path):
    """Ingest one Notion chunk (NOTION_MEMBER_A only) + one GDrive chunk
    (owned by GDRIVE_OWNER) via turbovec."""
    monkeypatch.setattr(srch, "embed_query", lambda q: _vec(0))

    from app.ingestion.file_connector import stable_chunk_id as scid

    notion_source = "notion/page_rbac"
    notion_cid = int(scid(notion_source, 0))
    gdrive_source = "gdrive/file_rbac"
    gdrive_cid = int(scid(gdrive_source, 0))

    chunks = [
        {
            "id": notion_cid,
            "vector": _vec(1),
            "text": "rbac-sentinel-notion page content",
            "source": notion_source,
            "chunk_index": 0,
            "file_type": "md",
            "source_type": "notion",
            "notion_meta": {"page_id": "page_rbac", "members": [NOTION_MEMBER_A]},
        },
        {
            "id": gdrive_cid,
            "vector": _vec(2),
            "text": "rbac-sentinel-gdrive file content",
            "source": gdrive_source,
            "chunk_index": 0,
            "file_type": "gdrive",
            "source_type": "gdrive",
            "gdrive_meta": {"file_id": "file_rbac", "members": [GDRIVE_OWNER]},
        },
    ]

    tvs.upsert_chunks(chunks)
    srch.update_bm25_corpus([
        {"text": c["text"], "source": c["source"], "chunk_index": c["chunk_index"],
         "source_type": c["source_type"]}
        for c in chunks
    ])
    return notion_cid, gdrive_cid


def test_notion_member_sees_notion_results(monkeypatch, tmp_path):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _ingest_notion_gdrive_chunks_for_search(monkeypatch, tmp_path)

    allowlist = get_allowed_chunk_ids(NOTION_MEMBER_A)
    results = hybrid_search("rbac-sentinel-notion", top_k=5, allowlist=allowlist)
    sources = [r["source"] for r in results]
    assert any("notion/" in s for s in sources), (
        f"NOTION_MEMBER_A should see Notion content. Got sources: {sources}"
    )


def test_notion_outsider_sees_zero_notion_results(monkeypatch, tmp_path):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _ingest_notion_gdrive_chunks_for_search(monkeypatch, tmp_path)

    allowlist = get_allowed_chunk_ids(NOTION_OUTSIDER)
    results = hybrid_search("rbac-sentinel-notion", top_k=5, allowlist=allowlist)
    assert results == [], f"Outsider should get zero Notion results. Got: {results}"


def test_gdrive_owner_sees_gdrive_results(monkeypatch, tmp_path):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _ingest_notion_gdrive_chunks_for_search(monkeypatch, tmp_path)

    allowlist = get_allowed_chunk_ids(str(GDRIVE_OWNER))
    results = hybrid_search("rbac-sentinel-gdrive", top_k=5, allowlist=allowlist)
    sources = [r["source"] for r in results]
    assert any("gdrive/" in s for s in sources), (
        f"Owner should see gdrive content. Got sources: {sources}"
    )


def test_gdrive_non_owner_sees_zero_gdrive_results(monkeypatch, tmp_path):
    monkeypatch.setattr("app.auth.permissions.settings.rbac_default_policy", "deny")
    _ingest_notion_gdrive_chunks_for_search(monkeypatch, tmp_path)

    allowlist = get_allowed_chunk_ids("99")
    results = hybrid_search("rbac-sentinel-gdrive", top_k=5, allowlist=allowlist)
    assert results == [], f"Non-owner should get zero gdrive results. Got: {results}"
