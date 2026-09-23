from app.db.turbovec_store import delete_by_source, upsert_chunks
from app.ingestion.embedder import embed_texts
from app.ingestion.file_connector import stable_chunk_id
from app.retrieval.searcher import update_bm25_corpus


def store_chunks(chunks: list[dict]) -> int:
    """Embed chunks, replace each source's old chunks, write turbovec + BM25.

    Each chunk must already carry text, source, chunk_index, source_type and
    file_type. Mutates chunks in place (adds id and vector). upsert_chunks()
    checkpoints atomically before returning.
    """
    vectors = embed_texts([c["text"] for c in chunks])
    for source in dict.fromkeys(c["source"] for c in chunks):
        delete_by_source(source)
    for c, v in zip(chunks, vectors):
        c["id"] = stable_chunk_id(c["source"], c["chunk_index"])
        c["vector"] = v
        c["file_type"] = c["file_type"].lower()
    stored = upsert_chunks(chunks)
    update_bm25_corpus([
        {k: c[k] for k in ("text", "source", "chunk_index", "source_type")}
        for c in chunks
    ])
    return stored
