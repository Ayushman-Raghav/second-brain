import numpy as np
import pytest
import app.db.turbovec_store as tvs
import app.retrieval.searcher as srch
from app.db.turbovec_store import upsert_chunks, search_vectors
from app.retrieval.searcher import hybrid_search, update_bm25_corpus, clear_bm25_corpus


def _unit_vec(dim: int = 384) -> list[float]:
    v = np.random.randn(dim).astype(np.float32)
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


def test_source_type_stored_and_returned():
    chunk = {
        "id": 1,
        "vector": _unit_vec(),
        "text": "Q: test\nA: answer text",
        "source": "answer::abc123",
        "chunk_index": 0,
        "file_type": "answer",
        "source_type": "answer",
    }
    upsert_chunks([chunk])
    results = search_vectors(_unit_vec(), top_k=1)
    assert results[0]["source_type"] == "answer"


def test_document_chunk_defaults_to_document_source_type():
    chunk = {
        "id": 2,
        "vector": _unit_vec(),
        "text": "Some document text.",
        "source": "doc.md",
        "chunk_index": 0,
        "file_type": "md",
    }
    upsert_chunks([chunk])
    results = search_vectors(_unit_vec(), top_k=1)
    assert results[0]["source_type"] == "document"


def test_filed_answer_surfaces_in_top3(monkeypatch):
    query_vec = _unit_vec()

    # Add regular document chunks with random vectors (low relevance to query_vec)
    for i in range(5):
        chunk = {
            "id": i + 10,
            "vector": _unit_vec(),
            "text": f"Document chunk {i} about unrelated topic.",
            "source": f"doc_{i}.md",
            "chunk_index": 0,
            "file_type": "md",
            "source_type": "document",
        }
        upsert_chunks([chunk])
        update_bm25_corpus([{
            "text": chunk["text"],
            "source": chunk["source"],
            "chunk_index": 0,
            "source_type": "document",
        }])

    # Add a filed answer with the EXACT query vector (perfectly relevant)
    answer_chunk = {
        "id": 9999,
        "vector": query_vec,
        "text": "Q: What is the data model?\nA: Chunks are stored in turbovec.",
        "source": "answer::deadbeef1234",
        "chunk_index": 0,
        "file_type": "answer",
        "source_type": "answer",
    }
    upsert_chunks([answer_chunk])
    update_bm25_corpus([{
        "text": answer_chunk["text"],
        "source": answer_chunk["source"],
        "chunk_index": 0,
        "source_type": "answer",
    }])

    monkeypatch.setattr(srch, "embed_query", lambda q: query_vec)
    monkeypatch.setattr(srch.settings, "filed_answer_boost", 1.5)

    results = hybrid_search("What is the data model?", top_k=3)
    sources = [r["source"] for r in results]
    assert any("answer::" in s for s in sources), f"Filed answer not in top-3. Got: {sources}"


def test_answer_boost_increases_rrf_score(monkeypatch):
    query_vec = _unit_vec()

    doc_chunk = {
        "id": 1,
        "vector": query_vec,
        "text": "Document text.",
        "source": "doc.md",
        "chunk_index": 0,
        "file_type": "md",
        "source_type": "document",
    }
    answer_chunk = {
        "id": 2,
        "vector": query_vec,
        "text": "Q: query\nA: answer",
        "source": "answer::xyz",
        "chunk_index": 0,
        "file_type": "answer",
        "source_type": "answer",
    }
    upsert_chunks([doc_chunk, answer_chunk])

    monkeypatch.setattr(srch, "embed_query", lambda q: query_vec)
    monkeypatch.setattr(srch.settings, "filed_answer_boost", 2.0)

    results = hybrid_search("query", top_k=2, use_bm25=False)
    assert results[0]["source"] == "answer::xyz", (
        f"Answer chunk should rank first with boost=2.0. Got: {[r['source'] for r in results]}"
    )
