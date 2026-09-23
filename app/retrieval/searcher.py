import json
import os

from rank_bm25 import BM25Okapi
from loguru import logger
from app.db.turbovec_store import search_vectors
from app.ingestion.embedder import embed_query
from app.ingestion.file_connector import stable_chunk_id
from app.config import settings


_bm25_corpus: list[dict] = []


def _corpus_path() -> str:
    # Lives beside the turbovec index it mirrors; read at call time so tests
    # that point indices_dir at a tmp dir never touch the live file.
    return os.path.join(settings.indices_dir, "bm25_corpus.json")


def _save_bm25_corpus() -> None:
    # ponytail: rewrites the whole file per update; append-only JSONL if ingest gets slow
    os.makedirs(settings.indices_dir, exist_ok=True)
    path = _corpus_path()
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(_bm25_corpus, f)
    os.replace(path + ".tmp", path)


def load_bm25_corpus() -> None:
    global _bm25_corpus
    try:
        with open(_corpus_path(), encoding="utf-8") as f:
            _bm25_corpus = json.load(f)
    except FileNotFoundError:
        _bm25_corpus = []
    logger.info(f"BM25 corpus loaded: {len(_bm25_corpus)} chunks")


def update_bm25_corpus(chunks: list[dict]) -> None:
    # Replace, not append: mirrors delete_by_source(source) on the turbovec side.
    # Callers must pass every chunk of a source in one call.
    global _bm25_corpus
    incoming = {c["source"] for c in chunks}
    _bm25_corpus = [d for d in _bm25_corpus if d["source"] not in incoming] + chunks
    _save_bm25_corpus()
    logger.debug(f"BM25 corpus now has {len(_bm25_corpus)} chunks")


def clear_bm25_corpus() -> None:
    global _bm25_corpus
    _bm25_corpus = []
    try:
        os.remove(_corpus_path())
    except FileNotFoundError:
        pass


def _bm25_search(
    query: str,
    top_k: int,
    allowlist: set[int] | None = None,
) -> list[dict]:
    if not _bm25_corpus:
        return []

    if allowlist is not None:
        corpus = [
            doc for doc in _bm25_corpus
            if stable_chunk_id(doc["source"], doc["chunk_index"]) in allowlist
        ]
    else:
        corpus = _bm25_corpus

    if not corpus:
        return []

    tokenized_corpus = [doc["text"].lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query.lower().split())

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

    return [
        {
            "text": corpus[i]["text"],
            "source": corpus[i]["source"],
            "score": round(float(s), 4),
            "chunk_index": corpus[i]["chunk_index"],
            "source_type": corpus[i].get("source_type", "document"),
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

    for dk, doc in docs.items():
        doc["rrf_score"] = round(scores[dk], 6)

    return sorted(docs.values(), key=lambda d: d["rrf_score"], reverse=True)


def _boost_filed_answers(results: list[dict], score_key: str) -> list[dict]:
    boost = settings.filed_answer_boost
    if boost == 1.0:
        return results
    for doc in results:
        if doc.get("source_type") == "answer":
            doc[score_key] = round(doc[score_key] * boost, 6)
    return sorted(results, key=lambda d: d[score_key], reverse=True)


def hybrid_search(
    query: str,
    top_k: int = 5,
    use_bm25: bool = True,
    allowlist: set[int] | None = None,
) -> list[dict]:
    query_vector = embed_query(query)
    vector_results = search_vectors(query_vector, top_k=top_k * 2, allowlist=allowlist)
    for r in vector_results:
        r["method"] = "vector"

    if not use_bm25 or not _bm25_corpus:
        boosted = _boost_filed_answers(vector_results, "score")
        return boosted[:top_k]

    bm25_results = _bm25_search(query, top_k=top_k * 2, allowlist=allowlist)
    merged = _reciprocal_rank_fusion(vector_results, bm25_results)
    boosted = _boost_filed_answers(merged, "rrf_score")
    logger.debug(f"Hybrid: {len(vector_results)} vector + {len(bm25_results)} bm25 → {len(boosted)} merged")
    return boosted[:top_k]