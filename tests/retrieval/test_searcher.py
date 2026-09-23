import app.retrieval.searcher as srch


def _chunk(source: str, i: int, text: str) -> dict:
    return {"text": text, "source": source, "chunk_index": i, "source_type": "document"}


def test_resync_replaces_stale_bm25_entries(monkeypatch, tmp_path):
    monkeypatch.setattr(srch.settings, "indices_dir", str(tmp_path))
    srch.clear_bm25_corpus()

    srch.update_bm25_corpus([_chunk("a", 0, "old a0"), _chunk("a", 1, "old a1")])
    srch.update_bm25_corpus([_chunk("b", 0, "b0")])
    srch.update_bm25_corpus([_chunk("a", 0, "new a0")])  # re-sync: a shrank to 1 chunk

    texts = sorted(d["text"] for d in srch._bm25_corpus)
    assert texts == ["b0", "new a0"]

    srch.load_bm25_corpus()  # persisted state matches
    assert sorted(d["text"] for d in srch._bm25_corpus) == ["b0", "new a0"]
    srch.clear_bm25_corpus()
