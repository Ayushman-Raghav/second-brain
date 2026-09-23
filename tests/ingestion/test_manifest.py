import pytest
import app.ingestion.manifest as m
import app.db.turbovec_store as tvs
import app.retrieval.searcher as srch
from app.ingestion.manifest import (
    compute_file_hash,
    is_unchanged,
    load_manifest,
    save_manifest,
    record_ingestion,
)


# ── Pure manifest unit tests ──────────────────────────────────────────────────

def test_unchanged_detected_after_record(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_bytes(b"hello world")
    fh = compute_file_hash(f)
    manifest = {}
    record_ingestion(f, fh, [1, 2], manifest)
    assert is_unchanged(f, manifest)


def test_changed_detected_after_modification(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_bytes(b"hello world")
    fh = compute_file_hash(f)
    manifest = {}
    record_ingestion(f, fh, [1], manifest)
    f.write_bytes(b"hello world MODIFIED")
    assert not is_unchanged(f, manifest)


def test_new_file_not_in_manifest(tmp_path):
    f = tmp_path / "new.txt"
    f.write_bytes(b"brand new")
    assert not is_unchanged(f, {})


def test_save_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(m.settings, "indices_dir", str(tmp_path))
    manifest = {
        "some/path.txt": {
            "hash": "abc123",
            "ingested_at": "2026-01-01T00:00:00+00:00",
            "chunk_ids": [10, 20],
        }
    }
    save_manifest(manifest)
    loaded = load_manifest()
    assert loaded == manifest


def test_empty_manifest_when_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(m.settings, "indices_dir", str(tmp_path))
    assert load_manifest() == {}


# ── Integration: 0 new chunks on second ingest ───────────────────────────────

@pytest.fixture()
def isolated_stores(monkeypatch, tmp_path):
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    monkeypatch.setattr(tvs.settings, "indices_dir", str(tmp_path))
    monkeypatch.setattr(tvs.settings, "embedding_model", "all-MiniLM-L6-v2")
    monkeypatch.setattr(m.settings, "indices_dir", str(tmp_path))
    srch.clear_bm25_corpus()
    yield tmp_path
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    srch.clear_bm25_corpus()


def test_second_ingest_produces_zero_chunks(isolated_stores, monkeypatch):
    tmp_path = isolated_stores
    doc = tmp_path / "readme.md"
    doc.write_text("# Title\nSome meaningful content for the ingestion test.")

    import app.ingestion.store as store
    monkeypatch.setattr(store, "embed_texts", lambda texts: [[0.0] * 384] * len(texts))

    from app.api.routes import _ingest_file

    manifest = {}
    r1 = _ingest_file(doc, force=False, manifest=manifest)
    assert r1["status"] == "ok"
    assert r1["chunks_stored"] > 0

    r2 = _ingest_file(doc, force=False, manifest=manifest)
    assert r2["status"] == "skipped - unchanged"
    assert r2["chunks_stored"] == 0


def test_force_flag_reingests_unchanged_file(isolated_stores, monkeypatch):
    tmp_path = isolated_stores
    doc = tmp_path / "readme.md"
    doc.write_text("# Title\nSome content.")

    import app.ingestion.store as store
    monkeypatch.setattr(store, "embed_texts", lambda texts: [[0.0] * 384] * len(texts))

    from app.api.routes import _ingest_file

    manifest = {}
    _ingest_file(doc, force=False, manifest=manifest)

    r2 = _ingest_file(doc, force=True, manifest=manifest)
    assert r2["status"] == "ok"
    assert r2["chunks_stored"] > 0
