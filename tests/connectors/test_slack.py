"""
Connector tests — no live Slack API calls anywhere in this file.

Unit tests:  exercise SlackConnector logic with a mocked WebClient.
Integration: write .raw/slack/ files → ingest → hybrid_search confirms
             Slack-only content surfaces; then test deletion cleanup.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import app.db.turbovec_store as tvs
import app.retrieval.searcher as srch
from app.connectors.slack import SlackConnector, _ts_to_filename, _ts_to_iso
from app.ingestion.file_connector import parse_frontmatter, render_frontmatter, strip_frontmatter
from app.retrieval.searcher import clear_bm25_corpus, hybrid_search


# ── Fixtures ─────────────────────────────────────────────────────────────────

CHANNEL_ID = "C1TEST0001"
CHANNEL_NAME = "general"
MEMBERS = ["U001", "U002", "U003"]

MSGS = [
    {"type": "message", "ts": "1000000001.000001", "user": "U001",
     "text": "xenofluorescent-alpha: the deployment is live"},
    {"type": "message", "ts": "1000000002.000002", "user": "U002",
     "text": "xenofluorescent-beta: rollback initiated at 14:30"},
    {"type": "message", "ts": "1000000003.000003", "user": "U003",
     "text": "xenofluorescent-gamma: metrics look stable now"},
]


def _make_client(messages: list[dict], members: list[str] = MEMBERS) -> MagicMock:
    """Return a mock WebClient that yields the given messages/members."""
    client = MagicMock()
    client.conversations_info.return_value = {
        "channel": {"id": CHANNEL_ID, "name": CHANNEL_NAME, "is_private": False}
    }
    client.conversations_members.return_value = {
        "members": members,
        "response_metadata": {"next_cursor": ""},
    }
    client.conversations_history.return_value = {
        "messages": messages,
        "has_more": False,
        "response_metadata": {"next_cursor": ""},
    }
    return client


@pytest.fixture()
def connector(tmp_path) -> SlackConnector:
    c = SlackConnector(
        bot_token="xoxb-test",
        channel_id=CHANNEL_ID,
        raw_dir=str(tmp_path / ".raw" / "slack"),
    )
    c.client = _make_client(MSGS)
    return c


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


# ── Helper: unit vectors for deterministic embed mock ────────────────────────

def _vec(seed: int, dim: int = 384) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


# ── Unit: ts helpers ──────────────────────────────────────────────────────────

def test_ts_to_filename():
    name = _ts_to_filename("C123", "1234567890.000100")
    assert name == "C123_1234567890_000100.md"


def test_ts_to_iso():
    iso = _ts_to_iso("0.0")
    assert iso.startswith("1970-01-01")


# ── Unit: write_raw_file ──────────────────────────────────────────────────────

def test_write_raw_file_creates_markdown(connector, tmp_path):
    channel_info = {"id": CHANNEL_ID, "name": CHANNEL_NAME, "is_private": False}
    path = connector.write_raw_file(MSGS[0], channel_info, MEMBERS)

    assert path.exists()
    content = path.read_text()
    assert "---" in content
    assert f"slack/{CHANNEL_NAME}/" in content
    assert "xenofluorescent-alpha" in content


def test_write_raw_file_frontmatter_fields(connector, tmp_path):
    channel_info = {"id": CHANNEL_ID, "name": CHANNEL_NAME, "is_private": False}
    path = connector.write_raw_file(MSGS[0], channel_info, MEMBERS)

    fm = parse_frontmatter(path.read_text())
    assert fm["channel"] == CHANNEL_NAME
    assert fm["channel_id"] == CHANNEL_ID
    assert fm["author"] == "U001"
    assert fm["source"].startswith(f"slack/{CHANNEL_NAME}/")


def test_write_raw_file_preserves_members(connector, tmp_path):
    channel_info = {"id": CHANNEL_ID, "name": CHANNEL_NAME, "is_private": False}
    path = connector.write_raw_file(MSGS[0], channel_info, MEMBERS)

    fm = parse_frontmatter(path.read_text())
    assert isinstance(fm["members"], list)
    assert set(fm["members"]) == set(MEMBERS)


# ── Unit: sync writes files ───────────────────────────────────────────────────

def test_sync_writes_one_file_per_message(connector, tmp_path):
    result = connector.sync()
    assert result["written"] == len(MSGS)
    files = list(connector.raw_dir.glob(f"{CHANNEL_ID}_*.md"))
    assert len(files) == len(MSGS)


def test_sync_detects_deleted_messages(connector, tmp_path):
    # First sync: 3 messages
    connector.sync()
    assert len(list(connector.raw_dir.glob("*.md"))) == 3

    # Simulate deletion: only first 2 messages remain in Slack
    connector.client = _make_client(MSGS[:2])
    result = connector.sync()

    assert result["deleted"] == 1
    assert len(list(connector.raw_dir.glob("*.md"))) == 2


def test_sync_deleted_file_matches_missing_message(connector, tmp_path):
    connector.sync()
    stale_path = connector.message_to_filepath(MSGS[2])

    connector.client = _make_client(MSGS[:2])
    result = connector.sync()

    assert str(stale_path) in result["deleted_paths"]
    assert not stale_path.exists()


# ── Unit: frontmatter strip (file_connector) ─────────────────────────────────

def test_strip_frontmatter_removes_yaml_block():
    text = "---\nkey: value\n---\n\nHello world\n"
    assert strip_frontmatter(text) == "\nHello world\n"


def test_strip_frontmatter_leaves_non_fm_text():
    text = "No frontmatter here."
    assert strip_frontmatter(text) == text


def test_parse_frontmatter_list_field():
    text = "---\nmembers:\n  - U001\n  - U002\n---\n\nBody\n"
    fm = parse_frontmatter(text)
    assert fm["members"] == ["U001", "U002"]


def test_parse_frontmatter_colon_containing_value_round_trips():
    """Regression test: the old hand-rolled colon-escape hack permanently
    corrupted any value containing ": " (confirmed in recon). yaml.safe_dump
    quotes it instead, and it must come back byte-for-byte identical."""
    data = {"message": "Rollback initiated at 14:30, status: ok"}
    rendered = render_frontmatter(data)
    full = rendered + "\n\nBody\n"
    fm = parse_frontmatter(full)
    assert fm["message"] == data["message"]


def test_message_ts_and_thread_ts_survive_as_str(connector, tmp_path):
    """message_ts/thread_ts are digit-and-dot strings (e.g. "1748000000.000001")
    that PyYAML's default resolver would coerce to float. Confirm the custom
    loader keeps them as str through a full write/read round trip."""
    channel_info = {"id": CHANNEL_ID, "name": CHANNEL_NAME, "is_private": False}
    path = connector.write_raw_file(MSGS[0], channel_info, MEMBERS)

    fm = parse_frontmatter(path.read_text())
    assert isinstance(fm["message_ts"], str)
    assert isinstance(fm["thread_ts"], str)
    assert fm["message_ts"] == MSGS[0]["ts"]


def test_timestamp_iso8601_survives_as_str(connector, tmp_path):
    """timestamp is an ISO 8601 string that PyYAML's default resolver would
    coerce to datetime.datetime. Confirm it stays str."""
    channel_info = {"id": CHANNEL_ID, "name": CHANNEL_NAME, "is_private": False}
    path = connector.write_raw_file(MSGS[0], channel_info, MEMBERS)

    fm = parse_frontmatter(path.read_text())
    assert isinstance(fm["timestamp"], str)
    assert fm["timestamp"] == _ts_to_iso(MSGS[0]["ts"])


def test_sexagesimal_looking_value_survives_as_str():
    """"HH:MM:SS"-shaped plain values trigger PyYAML's default int resolver
    (sexagesimal notation, e.g. "12:34:56" -> 45296). Confirm the custom
    loader leaves it as the literal string instead."""
    data = {"note": "12:34:56"}
    rendered = render_frontmatter(data)
    full = rendered + "\n\nBody\n"
    fm = parse_frontmatter(full)
    assert fm["note"] == "12:34:56"
    assert isinstance(fm["note"], str)


# ── Integration: ingest Slack files, query, confirm surfaces ─────────────────

def _write_slack_files(raw_dir: Path) -> list[Path]:
    """Write three synthetic Slack message files and return their paths."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for i, msg in enumerate(MSGS):
        ts = msg["ts"]
        path = raw_dir / f"{CHANNEL_ID}_{ts.replace('.', '_')}.md"
        fm_lines = [
            "---",
            f"source: slack/{CHANNEL_NAME}/{ts}",
            f"channel: {CHANNEL_NAME}",
            f"channel_id: {CHANNEL_ID}",
            f"timestamp: {_ts_to_iso(ts)}",
            f"thread_ts: {ts}",
            f"message_ts: {ts}",
            f"author: {msg['user']}",
            "members:",
            "  - U001",
            "  - U002",
            "---",
            "",
            msg["text"],
            "",
        ]
        path.write_text("\n".join(fm_lines), encoding="utf-8")
        files.append(path)
    return files


@pytest.fixture()
def ingested_slack(tmp_path, monkeypatch):
    """Write Slack files, ingest them, return (raw_dir, manifest)."""
    import app.ingestion.manifest as mmod
    import app.ingestion.store as store

    monkeypatch.setattr(mmod.settings, "indices_dir", str(tmp_path))
    monkeypatch.setattr(store, "embed_texts", lambda texts: [_vec(i) for i in range(len(texts))])

    from app.api.routes import _ingest_file
    from app.ingestion.manifest import load_manifest, save_manifest

    raw_dir = tmp_path / ".raw" / "slack"
    files = _write_slack_files(raw_dir)

    manifest = load_manifest()
    for f in files:
        _ingest_file(f, force=False, manifest=manifest)
    save_manifest(manifest)

    return raw_dir, manifest


def test_slack_source_type_is_slack(ingested_slack):
    payloads = list(tvs._payload_store.values())
    slack_payloads = [p for p in payloads if p.get("source_type") == "slack"]
    assert slack_payloads, "Expected source_type='slack' in at least one chunk"


def test_slack_meta_stored_in_payload(ingested_slack):
    payloads = list(tvs._payload_store.values())
    slack_payloads = [p for p in payloads if p.get("slack_meta")]
    assert slack_payloads, "Expected slack_meta in at least one chunk"
    sm = slack_payloads[0]["slack_meta"]
    assert sm["channel_id"] == CHANNEL_ID
    assert sm["channel"] == CHANNEL_NAME


def test_slack_message_searchable_by_bm25(ingested_slack, monkeypatch):
    """Content only present in Slack messages should surface via BM25."""
    monkeypatch.setattr(srch, "embed_query", lambda q: _vec(0))
    monkeypatch.setattr(srch.settings, "filed_answer_boost", 1.0)

    results = hybrid_search("xenofluorescent-alpha deployment live", top_k=5)
    sources = [r["source"] for r in results]
    assert any("slack/" in s for s in sources), (
        f"Expected a Slack-sourced chunk in results. Got: {sources}"
    )


def test_slack_source_name_uses_frontmatter(ingested_slack):
    """Chunk source should be ``slack/<channel>/<ts>``, not the filename."""
    sources = {p["source"] for p in tvs._payload_store.values()}
    assert any(s.startswith("slack/") for s in sources), (
        f"Expected source names starting with 'slack/'. Got: {sources}"
    )


# ── Integration: deletion cleanup ────────────────────────────────────────────

def test_deletion_removes_chunks(tmp_path, monkeypatch):
    """Deleting a raw file + re-running ingest removes its chunks."""
    import app.ingestion.manifest as mmod
    import app.ingestion.store as store

    monkeypatch.setattr(mmod.settings, "indices_dir", str(tmp_path))
    monkeypatch.setattr(store, "embed_texts", lambda texts: [_vec(i) for i in range(len(texts))])

    from app.api.routes import _ingest_file
    from app.ingestion.manifest import load_manifest, save_manifest, purge_stale_entries

    raw_dir = tmp_path / ".raw" / "slack"
    files = _write_slack_files(raw_dir)

    # First ingest: all 3 messages
    manifest = load_manifest()
    for f in files:
        _ingest_file(f, force=False, manifest=manifest)
    save_manifest(manifest)

    initial_count = len(tvs._payload_store)
    assert initial_count > 0

    # Simulate Slack deletion: remove the third message's raw file
    deleted_file = files[2]
    deleted_source = f"slack/{CHANNEL_NAME}/{MSGS[2]['ts']}"
    deleted_file.unlink()

    # Manifest-driven cleanup on re-ingest
    manifest = load_manifest()
    cleaned = purge_stale_entries(manifest, raw_dir.resolve())
    save_manifest(manifest)

    assert deleted_source in cleaned
    assert not any(p["source"] == deleted_source for p in tvs._payload_store.values()), (
        "Chunks for deleted message should have been removed from the store"
    )


# ── Edit / update ─────────────────────────────────────────────────────────────

def test_edit_replaces_chunk_not_duplicates(tmp_path, monkeypatch):
    """Editing a .md file body while keeping the frontmatter source identity
    must produce exactly one chunk for that source after re-ingest, and the
    chunk text must reflect the edit — not the original content."""
    import app.ingestion.manifest as mmod
    import app.ingestion.store as store

    monkeypatch.setattr(mmod.settings, "indices_dir", str(tmp_path))
    monkeypatch.setattr(store, "embed_texts", lambda texts: [_vec(i) for i in range(len(texts))])

    from app.api.routes import _ingest_file
    from app.ingestion.manifest import load_manifest, save_manifest

    ts = "1000000099.000001"
    source = f"slack/{CHANNEL_NAME}/{ts}"
    raw_dir = tmp_path / ".raw" / "slack"
    raw_dir.mkdir(parents=True)
    msg_path = raw_dir / f"{CHANNEL_ID}_{ts.replace('.', '_')}.md"

    def _write(body: str) -> None:
        msg_path.write_text(
            "---\n"
            f"source: {source}\n"
            f"channel: {CHANNEL_NAME}\n"
            f"channel_id: {CHANNEL_ID}\n"
            f"timestamp: {_ts_to_iso(ts)}\n"
            f"thread_ts: {ts}\n"
            f"message_ts: {ts}\n"
            "author: U001\n"
            "members:\n"
            "  - U001\n"
            "---\n"
            "\n"
            f"{body}\n",
            encoding="utf-8",
        )

    # ── First ingest ──────────────────────────────────────────────────────
    _write("The sprint planning is at 9am tomorrow.")
    manifest = load_manifest()
    _ingest_file(msg_path, force=False, manifest=manifest)
    save_manifest(manifest)

    after_first = [p for p in tvs._payload_store.values() if p["source"] == source]
    assert len(after_first) == 1, f"Expected 1 chunk after first ingest, got {len(after_first)}"
    assert "9am" in after_first[0]["text"]

    # ── Edit the body — frontmatter (and therefore source) unchanged ──────
    _write("The sprint planning has been RESCHEDULED to 11am.")

    # ── Re-ingest ─────────────────────────────────────────────────────────
    manifest = load_manifest()
    result = _ingest_file(msg_path, force=False, manifest=manifest)
    save_manifest(manifest)

    assert result["status"] == "ok", (
        f"Re-ingest should proceed because the file hash changed. Got: {result}"
    )

    # ── Exactly one chunk, text reflects the edit ─────────────────────────
    after_edit = [p for p in tvs._payload_store.values() if p["source"] == source]
    assert len(after_edit) == 1, (
        f"Expected exactly 1 chunk for '{source}' after edit, found {len(after_edit)}"
    )
    assert "RESCHEDULED" in after_edit[0]["text"], (
        f"Updated text not found in chunk. Actual text: {after_edit[0]['text']!r}"
    )
    assert "9am" not in after_edit[0]["text"], (
        "Stale original text should be gone after re-ingest"
    )


def test_remaining_messages_survive_deletion(tmp_path, monkeypatch):
    """After deleting one file, the other two messages stay searchable."""
    import app.ingestion.manifest as mmod
    import app.ingestion.store as store

    monkeypatch.setattr(mmod.settings, "indices_dir", str(tmp_path))
    monkeypatch.setattr(store, "embed_texts", lambda texts: [_vec(i) for i in range(len(texts))])

    from app.api.routes import _ingest_file
    from app.ingestion.manifest import load_manifest, save_manifest, purge_stale_entries

    raw_dir = tmp_path / ".raw" / "slack"
    files = _write_slack_files(raw_dir)

    manifest = load_manifest()
    for f in files:
        _ingest_file(f, force=False, manifest=manifest)
    save_manifest(manifest)

    # Delete third message
    files[2].unlink()
    manifest = load_manifest()
    purge_stale_entries(manifest, raw_dir.resolve())
    save_manifest(manifest)

    # Sources for messages 0 and 1 should still be present
    remaining_sources = {p["source"] for p in tvs._payload_store.values()}
    assert f"slack/{CHANNEL_NAME}/{MSGS[0]['ts']}" in remaining_sources
    assert f"slack/{CHANNEL_NAME}/{MSGS[1]['ts']}" in remaining_sources
