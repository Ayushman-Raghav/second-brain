from rank_bm25 import BM25Okapi
from loguru import logger
from app.db.qdrant_store import search_vectors
from app.ingestion.embedder import embed_query


_bm25_corpus: list[dict] = []


def update_bm25_corpus(chunks: list[dict]) -> None:
    global _bm25_corpus
    _bm25_corpus.extend(chunks)
    logger.debug(f"BM25 corpus now has {len(_bm25_corpus)} chunks")


def clear_bm25_corpus() -> None:
    global _bm25_corpus
    _bm25_corpus = []


def _bm25_search(query: str, top_k: int) -> list[dict]:
    if not _bm25_corpus:
        return []

    tokenized_corpus = [doc["text"].lower().split() for doc in _bm25_corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query.lower().split())

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

    return [
        {
            "text": _bm25_corpus[i]["text"],
            "source": _bm25_corpus[i]["source"],
            "score": round(float(s), 4),
            "chunk_index": _bm25_corpus[i]["chunk_index"],
            "method": "bm25",
        }
        for i, s in ranked
        if s > 0
    ]


def _reciprocal_rank_fusion(
    vector_results: list[dict],
    bm25_results: list[dict],
    k: int = 60,
) -> list[dict]:
    scores: dict[str, float] = {}
    docs: dict[str, dict] = {}

    def key(doc: dict) -> str:
        return f"{doc['source']}::{doc['chunk_index']}"

    for rank, doc in enumerate(vector_results):
        dk = key(doc)
        scores[dk] = scores.get(dk, 0) + 1 / (k + rank + 1)
        docs[dk] = {**doc, "method": "hybrid"}

    for rank, doc in enumerate(bm25_results):
        dk = key(doc)
        scores[dk] = scores.get(dk, 0) + 1 / (k + rank + 1)
        if dk not in docs:
            docs[dk] = {**doc, "method": "hybrid"}

    merged = sorted(docs.values(), key=lambda d: scores[key(d)], reverse=True)
    for doc in merged:
        doc["rrf_score"] = round(scores[key(doc)], 6)
    return merged


def hybrid_search(
    qdrant_client,
    query: str,
    top_k: int = 5,
    use_bm25: bool = True,
) -> list[dict]:
    query_vector = embed_query(query)
    vector_results = search_vectors(qdrant_client, query_vector, top_k=top_k * 2)
    for r in vector_results:
        r["method"] = "vector"

    if not use_bm25 or not _bm25_corpus:
        return vector_results[:top_k]

    bm25_results = _bm25_search(query, top_k=top_k * 2)
    merged = _reciprocal_rank_fusion(vector_results, bm25_results)
    logger.debug(f"Hybrid: {len(vector_results)} vector + {len(bm25_results)} bm25 → {len(merged)} merged")
    return merged[:top_k]