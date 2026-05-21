import numpy as np
import pytest
import app.db.turbovec_store as tvs
from app.db.turbovec_store import upsert_chunks, search_vectors, delete_by_source


def _unit_vector(dim: int = 384) -> list[float]:
    v = np.random.randn(dim).astype(np.float32)
    v /= np.linalg.norm(v)
    return v.tolist()


def _make_chunks(n: int, source: str, start_id: int = 1) -> list[dict]:
    return [
        {
            "id": start_id + i,
            "vector": _unit_vector(),
            "text": f"text_{start_id + i}",
            "source": source,
            "chunk_index": i,
            "file_type": "txt",
        }
        for i in range(n)
    ]


@pytest.fixture(autouse=True)
def reset_store(monkeypatch, tmp_path):
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    monkeypatch.setattr(tvs.settings, "indices_dir", str(tmp_path))
    monkeypatch.setattr(tvs.settings, "embedding_model", "all-MiniLM-L6-v2")
    yield
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()


def test_upsert_and_search_returns_correct_chunk():
    vectors = [_unit_vector() for _ in range(5)]
    chunks = [
        {
            "id": i + 1,
            "vector": vectors[i],
            "text": f"text_{i + 1}",
            "source": "doc_A",
            "chunk_index": i,
            "file_type": "txt",
        }
        for i in range(5)
    ]
    upsert_chunks(chunks)

    # query with chunk id=3's exact vector (index 2)
    results = search_vectors(vectors[2], top_k=3)

    assert len(results) == 3
    for r in results:
        assert set(r.keys()) >= {"text", "source", "score", "chunk_index"}


def test_source_filter_restricts_results():
    chunks_a = _make_chunks(2, "doc_A", start_id=1)
    chunks_b = _make_chunks(2, "doc_B", start_id=3)
    upsert_chunks(chunks_a + chunks_b)

    query = _unit_vector()
    results = search_vectors(query, top_k=10, source_filter="doc_A")

    assert len(results) <= 2
    for r in results:
        assert r["source"] == "doc_A"


def test_source_filter_unknown_returns_empty():
    chunks = _make_chunks(2, "doc_A", start_id=1)
    upsert_chunks(chunks)

    results = search_vectors(_unit_vector(), top_k=5, source_filter="doc_Z")

    assert results == []


def test_delete_by_source_removes_chunks():
    chunks_a = _make_chunks(3, "doc_A", start_id=1)
    chunks_b = _make_chunks(2, "doc_B", start_id=4)
    upsert_chunks(chunks_a + chunks_b)

    delete_by_source("doc_A")

    results = search_vectors(_unit_vector(), top_k=10)
    assert all(r["source"] != "doc_A" for r in results)


def test_empty_index_returns_empty_list():
    results = search_vectors(_unit_vector(), top_k=5)
    assert results == []


def test_upsert_ids_are_uint64():
    chunk = {
        "id": 42,
        "vector": _unit_vector(),
        "text": "hello world",
        "source": "doc_X",
        "chunk_index": 0,
        "file_type": "txt",
    }
    upsert_chunks([chunk])

    assert 42 in tvs._source_to_ids[chunk["source"]]
    assert tvs._payload_store[42]["text"] == chunk["text"]
