"""
Benchmark: Document Recall of the production hybrid retriever against the
Confluence subset of onyx-dot-app/EnterpriseRAG-Bench.

Direct-call pattern, mirrors scripts/benchmark_postgres_scale.py:
  hf_hub_download (parquet) -> chunk_text -> embed_texts -> stable_chunk_id
  -> upsert_chunks -> update_bm25_corpus -> hybrid_search

No server, no LLM API keys.

Isolation
---------
settings.indices_dir is repointed (first mutation in main()) at a fixed
benchmark dir, benchmarks/rag_bench_index/ -- NEVER the live indices/ dir.
The live indices/ tree is SHA256-hashed before the build and again after;
the script aborts (exit 3) if it changed.

Reusable corpus build
---------------------
The ~16.7k embeddings cost ~1h on CPU. They are computed once and persisted
by upsert_chunks()'s own checkpoint (main.tvim + payload.json) into the fixed
benchmark dir. A sidecar manifest.json records the exact corpus + embedding
config. On the next run, if manifest matches, the index is reloaded via the
normal production restart path (turbovec_store.get_index()) and the BM25
corpus is rebuilt from the reloaded payload store (no re-embedding). Any
manifest mismatch (embedding model/dim, chunk size, dataset, doc set, chunk
count) forces a full rebuild -- the persisted index is never trusted blindly.
Pass --rebuild (or RAG_BENCH_REBUILD=1) to force a fresh build.

Scoring (per PHASE 1 decisions):
  - corpus  = documents with source_type == "confluence"
  - queries = questions with "confluence" in source_types
  - gold    = expected_doc_ids that exist in the confluence corpus
  - DOCUMENT-LEVEL: a query is a hit@k if ANY retrieved chunk (rank <= k)
    belongs to ANY of that question's gold documents
  - allowlist=None (RBAC skipped)

Three retrieval modes, each through the PRODUCTION interface -- no benchmark
reimplementation of retrieval:
  - vector  = hybrid_search(q, use_bm25=False)     (pure vector arm)
  - bm25    = _bm25_search(q)                       (the exact fn hybrid_search
                                                     calls for its BM25 arm)
  - hybrid  = hybrid_search(q)                      (default production config)

Metrics per mode (overall + per question_type):
  - R@K      = fraction of questions whose gold doc appears in top-K (K=1,5,10)
  - Rank     = 1-based rank of the first retrieved chunk belonging to ANY gold
               doc in expected_doc_ids; MISS if absent from the retrieved list
  - MRR      = mean(1/Rank); MISS contributes 0
  - NDCG@10  = binary relevance, gain taken from the first relevant retrieved
               chunk only, IDCG normalised to one ideal hit at rank 1
               -> NDCG@10 = 1/log2(Rank+1) if Rank<=10 else 0
EnterpriseRAG-Bench questions carry NO difficulty field; question_type is the
only categorical split and is what "per-difficulty" is reported against here.

Usage:
    python scripts/benchmark_enterprise_rag_recall.py            # build corpus, stop
    python scripts/benchmark_enterprise_rag_recall.py --score    # build/reuse, then evaluate
    python scripts/benchmark_enterprise_rag_recall.py --rebuild --score
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

from loguru import logger

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Per-chunk/per-query INFO/DEBUG is unusable noise at corpus scale.
logger.remove()
logger.add(sys.stderr, level="WARNING")

from app.config import settings
import app.db.turbovec_store as tvs
from app.db.turbovec_store import upsert_chunks
# _bm25_search: the exact production function hybrid_search() calls for its BM25
# arm. Imported directly (not reimplemented) -- same pattern as the committed
# scripts/benchmark_retrieval_quality.py.
from app.retrieval.searcher import (
    hybrid_search, update_bm25_corpus, clear_bm25_corpus, _bm25_search,
)
import app.retrieval.searcher as _searcher
from app.ingestion.chunker import chunk_text
from app.ingestion.embedder import embed_texts, get_model
from app.ingestion.file_connector import stable_chunk_id

# ---------------------------------------------------------------------------
# STAGE 1 (benchmark-only): cache the BM25Okapi across query calls.
#
# Production _bm25_search() rebuilds BM25Okapi -- re-tokenises the entire corpus
# AND recomputes IDF -- on EVERY call (searcher.py:42-43). Over the 16,722-chunk
# Confluence corpus the benchmark pays that ~2x per question (bm25 mode + the
# bm25 arm of hybrid mode). BM25 is embedding-independent, so a single object
# serves the whole run -- and the later bge-large run over identical corpus text.
#
# This monkeypatch lives in the benchmark ONLY. app/retrieval/searcher.py is not
# touched. Scoring / ranking / output are byte-identical to the original
# (proved by `--smoke`): the ONLY change is that (tokenized_corpus, BM25Okapi)
# is memoised instead of rebuilt. The allowlist branch is deliberately NOT
# cached -- it falls straight through to the original implementation. The
# benchmark always passes allowlist=None, so every benchmark call is cached.
# ---------------------------------------------------------------------------
from rank_bm25 import BM25Okapi as _BM25Okapi

_ORIG_BM25_SEARCH = _searcher._bm25_search
_BM25_CACHE: dict = {}   # (id(corpus), len(corpus)) -> (corpus, BM25Okapi)


def _cached_bm25_search(query: str, top_k: int, allowlist: set[int] | None = None) -> list[dict]:
    corpus = _searcher._bm25_corpus
    if allowlist is not None:
        # ponytail: subset IDF != full-corpus IDF, so a cached full-corpus
        # object would be wrong here. Benchmark never takes this path.
        return _ORIG_BM25_SEARCH(query, top_k, allowlist)
    if not corpus:
        return []
    ck = (id(corpus), len(corpus))
    cached = _BM25_CACHE.get(ck)
    if cached is None:
        tokenized_corpus = [doc["text"].lower().split() for doc in corpus]
        cached = _BM25Okapi(tokenized_corpus)
        _BM25_CACHE.clear()          # ponytail: one corpus per run; no LRU needed
        _BM25_CACHE[ck] = cached
    bm25 = cached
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


_searcher._bm25_search = _cached_bm25_search   # hybrid_search() picks this up via module global

DATASET = "onyx-dot-app/EnterpriseRAG-Bench"
SOURCE_TYPE = "confluence"
TOP_K = 10
KS = (1, 5, 10)
MODES = ("vector", "bm25", "hybrid")
EXPECTED_DOCS = 5189
EXPECTED_CHUNKS = 16722
EMBED_TIME_LIMIT_S = 2 * 60 * 60   # Option 1 approved: full 5,189-doc corpus (~63 min CPU)
CALIBRATION_SAMPLE = 200

BENCH_INDEX_DIR = REPO_ROOT / "benchmarks" / "rag_bench_index"
MANIFEST_PATH = BENCH_INDEX_DIR / "manifest.json"
RESULTS_PATH = REPO_ROOT / "scripts" / "rag_bench_results.json"


def _dir_hash(path: str) -> str:
    """SHA256 over (relative path + bytes) of every file under `path`."""
    if not os.path.isdir(path):
        return "MISSING"
    h = hashlib.sha256()
    for f in sorted(Path(path).rglob("*")):
        if f.is_file():
            h.update(f.relative_to(path).as_posix().encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def _has_confluence(source_types) -> bool:
    if isinstance(source_types, str):
        return SOURCE_TYPE in source_types
    return SOURCE_TYPE in list(source_types)


def _load_confluence_slice() -> tuple[list[dict], list[dict]]:
    """Pull the two parquet files straight from the Hub and filter in Python.

    `datasets.load_dataset` is avoided on purpose: the newest `datasets` that
    runs on Python 3.14 needs huggingface_hub>=1.0, which would force-bump the
    pinned 0.36.2 that transformers/sentence-transformers sit on. hf_hub_download
    + pyarrow needs neither.
    """
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    def _get(fname: str) -> str:
        # Network here is flaky; fall back to the local cache on any failure.
        try:
            return hf_hub_download(DATASET, fname, repo_type="dataset")
        except Exception as e:
            print(f"hf_hub_download({fname}) failed ({type(e).__name__}); using local cache", file=sys.stderr)
            return hf_hub_download(DATASET, fname, repo_type="dataset", local_files_only=True)

    docs_path = _get("data/documents/test.parquet")
    q_path = _get("data/questions/test.parquet")

    docs = [
        d for d in pq.read_table(docs_path).to_pylist()
        if d["source_type"] == SOURCE_TYPE
    ]
    questions = [
        q for q in pq.read_table(q_path).to_pylist()
        if _has_confluence(q["source_types"])
    ]
    return docs, questions


def _manifest_key(docs: list[dict]) -> dict:
    """The corpus + embedding fingerprint. A persisted index is only reused if
    every field here matches the sidecar manifest."""
    doc_ids = sorted(d["doc_id"] for d in docs)
    return {
        "dataset": DATASET,
        "source_type": SOURCE_TYPE,
        "embedding_model": settings.embedding_model,
        "embedding_dim": tvs.EMBEDDING_DIMS[settings.embedding_model],
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "n_docs": len(doc_ids),
        "doc_ids_sha256": hashlib.sha256("\n".join(doc_ids).encode()).hexdigest(),
    }


def _rebuild_bm25_from_payload() -> None:
    """BM25 corpus is in-memory only (not persisted). Rebuild it from the
    reloaded turbovec payload store -- cheap, no embedding."""
    update_bm25_corpus([
        {"text": p["text"], "source": p["source"], "chunk_index": p["chunk_index"],
         "source_type": p.get("source_type", "document")}
        for p in tvs._payload_store.values()
    ])


def _reset_state() -> None:
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    clear_bm25_corpus()


def _try_reuse(key: dict, force_rebuild: bool) -> dict | None:
    """If a matching persisted index exists, load it + rebuild BM25 and return
    its manifest. Otherwise return None (caller must build)."""
    if force_rebuild:
        return None
    if not (BENCH_INDEX_DIR / "main.tvim").exists() or not MANIFEST_PATH.exists():
        return None

    have = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    mismatch = {k: {"stored": have.get(k), "current": v} for k, v in key.items() if have.get(k) != v}
    if mismatch:
        print(f"Persisted index config mismatch -> full rebuild. Diffs: {mismatch}")
        return None

    tvs.get_index()  # production restart path: loads main.tvim + payload.json
    if len(tvs._payload_store) != have.get("n_chunks"):
        print(f"Persisted payload size {len(tvs._payload_store)} != manifest "
              f"{have.get('n_chunks')} -> full rebuild")
        _reset_state()
        return None

    _rebuild_bm25_from_payload()
    return have


def _build(docs: list[dict], key: dict) -> dict:
    """Full embed + ingest into a clean BENCH_INDEX_DIR. Writes manifest.json."""
    _reset_state()
    if BENCH_INDEX_DIR.exists():
        shutil.rmtree(BENCH_INDEX_DIR)
    BENCH_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    all_sub: list[dict] = []
    for d in docs:
        source = f"enterprise_rag_bench/{d['doc_id']}"
        content = f"{d['title']}\n\n{d['content']}"
        for sc in chunk_text(content, source):
            sc["source_type"] = "document"   # avoid authoritative/answer score boosts
            sc["file_type"] = SOURCE_TYPE
            all_sub.append(sc)

    if not all_sub:
        print("ERROR: confluence corpus produced 0 chunks", file=sys.stderr)
        sys.exit(1)

    # -- Embedding-time gate ----------------------------------------
    get_model()                     # load model once, outside the timed sample
    embed_texts(["warmup"])
    sample = [c["text"] for c in all_sub[:CALIBRATION_SAMPLE]]
    t0 = time.perf_counter()
    embed_texts(sample)
    per_chunk = (time.perf_counter() - t0) / len(sample)
    projected = per_chunk * len(all_sub)
    print(f"Chunks to embed:  {len(all_sub)}")
    print(f"Calibrated:       {per_chunk * 1000:.1f} ms/chunk  ->  projected {projected / 60:.1f} min")
    if projected > EMBED_TIME_LIMIT_S:
        print(f"HARD STOP: projected embed time {projected / 60:.1f} min exceeds "
              f"{EMBED_TIME_LIMIT_S // 60} min limit.", file=sys.stderr)
        sys.exit(2)

    t_embed = time.perf_counter()
    vectors = embed_texts([c["text"] for c in all_sub])
    embed_elapsed = time.perf_counter() - t_embed
    if len(vectors) != len(all_sub):
        print(f"ERROR: embedded {len(vectors)} vectors != {len(all_sub)} chunks", file=sys.stderr)
        sys.exit(1)

    for i, sc in enumerate(all_sub):
        sc["id"] = stable_chunk_id(sc["source"], sc["chunk_index"])
        sc["vector"] = vectors[i]

    stored = upsert_chunks(all_sub)   # checkpoints main.tvim + payload.json
    _rebuild_bm25_from_payload()

    manifest = {
        **key,
        "n_chunks": stored,
        "embed_elapsed_s": round(embed_elapsed, 1),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "chunks": len(all_sub),
        "embedded": len(vectors),
        "stored": stored,
        "embed_elapsed_s": embed_elapsed,
    }


def _retrieve(query: str, mode: str) -> list[dict]:
    """One retrieval pass through the production interface (best-first).
    Each result dict carries source + chunk_index + a score field."""
    if mode == "vector":
        return hybrid_search(query, top_k=TOP_K, use_bm25=False, allowlist=None)
    if mode == "bm25":
        return _searcher._bm25_search(query, top_k=TOP_K, allowlist=None)  # patched: cached
    if mode == "hybrid":
        return hybrid_search(query, top_k=TOP_K, allowlist=None)
    raise ValueError(f"unknown mode: {mode}")


def _first_gold_rank(results: list[dict], gold_chunks: set[int]) -> int | None:
    """1-based rank of the first retrieved chunk belonging to any gold doc."""
    for i, r in enumerate(results):
        if stable_chunk_id(r["source"], r["chunk_index"]) in gold_chunks:
            return i + 1
    return None


def _ndcg_at_10(rank: int | None) -> float:
    """Binary relevance, gain from the first relevant retrieved chunk only,
    IDCG normalised to one ideal hit at rank 1. Cutoff 10."""
    if rank is None or rank > 10:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def _agg(rows: list[dict], mode: str) -> dict:
    n = len(rows)
    def g(key: str) -> float:
        return round(sum(r["modes"][mode][key] for r in rows) / n, 4)
    return {
        "n": n,
        "recall@1": g("recall@1"), "recall@5": g("recall@5"), "recall@10": g("recall@10"),
        "mrr": g("rr"), "ndcg@10": g("ndcg@10"),
    }


def _score(docs: list[dict], questions: list[dict], live_hash_before: str,
           live_dir: str, reused: dict | None) -> None:
    # -- gold document -> production chunk-id set (from reloaded payload store) --
    doc_to_chunks: dict[str, set[int]] = {}
    for d in docs:
        ids = tvs._source_to_ids.get(f"enterprise_rag_bench/{d['doc_id']}", set())
        if ids:
            doc_to_chunks[d["doc_id"]] = set(ids)

    rows: list[dict] = []
    skipped_no_gold = 0
    multi_gold = 0
    for q in questions:
        gold_doc_ids = [d for d in list(q["expected_doc_ids"]) if d in doc_to_chunks]
        if not gold_doc_ids:
            skipped_no_gold += 1
            continue
        if len(gold_doc_ids) > 1:
            multi_gold += 1
        gold_chunks: set[int] = set()
        for d in gold_doc_ids:
            gold_chunks |= doc_to_chunks[d]

        rec: dict = {
            "qid": q["question_id"], "qtype": q["question_type"],
            "n_gold": len(gold_doc_ids), "gold_doc_ids": gold_doc_ids, "modes": {},
        }
        for mode in MODES:
            res = _retrieve(q["question"], mode)
            rank = _first_gold_rank(res, gold_chunks)
            retrieved = [
                {
                    "doc_id": r["source"].split("/", 1)[-1],
                    "chunk_index": r["chunk_index"],
                    "score": r.get("rrf_score", r.get("score")),
                    "is_gold": stable_chunk_id(r["source"], r["chunk_index"]) in gold_chunks,
                }
                for r in res
            ]
            rec["modes"][mode] = {
                "rank": rank,
                "recall@1": 1.0 if rank is not None and rank <= 1 else 0.0,
                "recall@5": 1.0 if rank is not None and rank <= 5 else 0.0,
                "recall@10": 1.0 if rank is not None and rank <= 10 else 0.0,
                "rr": (1.0 / rank) if rank is not None else 0.0,
                "ndcg@10": _ndcg_at_10(rank),
                "n_results": len(res),
                "retrieved": retrieved,
            }
        rows.append(rec)

    if not rows:
        print("ERROR: no scorable questions (none had a gold doc in the corpus)", file=sys.stderr)
        sys.exit(1)

    overall = {m: _agg(rows, m) for m in MODES}
    qtypes = sorted({r["qtype"] for r in rows})
    per_type = {qt: {m: _agg([r for r in rows if r["qtype"] == qt], m) for m in MODES}
                for qt in qtypes}

    # -- retrieval configuration actually used ---------------------------------
    print("=" * 92)
    print("RETRIEVAL CONFIGURATION (production, unmodified)")
    print("=" * 92)
    print(f"  embedding_model:            {settings.embedding_model}")
    print(f"  embedding_dim:              {tvs.EMBEDDING_DIMS[settings.embedding_model]}")
    print(f"  chunk_size / overlap:       {settings.chunk_size} / {settings.chunk_overlap} words")
    print(f"  turbovec bit_width:         4 (from get_index(): IdMapIndex(dim, bit_width=4))")
    print(f"  top_k (results scored):     {TOP_K}")
    print(f"  vector-only:  hybrid_search(use_bm25=False)  vector arm pool = top_k*2 = {TOP_K * 2}")
    print(f"  bm25-only:    _bm25_search(top_k={TOP_K})     BM25Okapi, s>0 filter")
    print(f"  hybrid:       hybrid_search()  arms pool top_k*2={TOP_K * 2}, RRF k=60 (hardcoded)")
    print(f"  filed_answer_boost:         {settings.filed_answer_boost} (source_type=='answer'; N/A here)")
    print(f"  authoritative_source_boost: {settings.authoritative_source_boost} (source_type=='authoritative'; N/A here)")
    print(f"  bench chunk source_type:    'document'  (neither boost triggers)")
    print(f"  allowlist:                  None (RBAC skipped)")
    print()

    print("=" * 92)
    print("ENTERPRISE-RAG-BENCH - DOCUMENT RECALL (Confluence subset)")
    print(f"{len(rows)} scored / {len(rows) + skipped_no_gold} confluence questions "
          f"({skipped_no_gold} skipped: no gold doc in corpus) | "
          f"{multi_gold} questions have >1 gold doc")
    print("Hit = any retrieved chunk (rank<=k) belongs to any gold doc (document-level)")
    print("=" * 92)
    hdr = f"{'mode':<10}{'n':<5}{'R@1':<9}{'R@5':<9}{'R@10':<9}{'MRR':<9}{'NDCG@10':<9}"
    print(hdr)
    print("-" * 92)
    for m in MODES:
        o = overall[m]
        print(f"{m:<10}{o['n']:<5}{o['recall@1']:<9.3f}{o['recall@5']:<9.3f}"
              f"{o['recall@10']:<9.3f}{o['mrr']:<9.3f}{o['ndcg@10']:<9.3f}")
    print("=" * 92)

    print("\nPER question_type  (EnterpriseRAG-Bench has no difficulty field)")
    print("-" * 92)
    print(f"{'question_type':<24}{'n':<5}{'mode':<10}{'R@1':<8}{'R@5':<8}{'R@10':<8}{'MRR':<8}{'NDCG@10':<8}")
    for qt in qtypes:
        for m in MODES:
            a = per_type[qt][m]
            print(f"{qt:<24}{a['n']:<5}{m:<10}{a['recall@1']:<8.3f}{a['recall@5']:<8.3f}"
                  f"{a['recall@10']:<8.3f}{a['mrr']:<8.3f}{a['ndcg@10']:<8.3f}")
        print()

    print("=" * 92)
    print("PER-QUERY GOLD-DOCUMENT RANK  (MISS = no gold chunk in top-10)")
    print("-" * 92)
    print(f"{'qid':<10}{'question_type':<24}{'n_gold':<8}{'vector':<9}{'bm25':<9}{'hybrid':<9}")
    def _r(v):  # noqa: ANN001
        return "MISS" if v is None else str(v)
    for r in rows:
        print(f"{r['qid']:<10}{r['qtype']:<24}{r['n_gold']:<8}"
              f"{_r(r['modes']['vector']['rank']):<9}{_r(r['modes']['bm25']['rank']):<9}"
              f"{_r(r['modes']['hybrid']['rank']):<9}")

    for m in MODES:
        misses = [r for r in rows if r["modes"][m]["rank"] is None]
        print()
        print("=" * 92)
        print(f"MISSES - {m}  ({len(misses)} / {len(rows)})")
        print("-" * 92)
        for r in misses:
            top = r["modes"][m]["retrieved"][:5]
            print(f"  {r['qid']} [{r['qtype']}]  gold={r['gold_doc_ids']}  "
                  f"n_results={r['modes'][m]['n_results']}")
            for i, t in enumerate(top, 1):
                sc = t["score"]
                sc_s = f"{sc:.4f}" if isinstance(sc, (int, float)) else str(sc)
                print(f"      {i}. {t['doc_id']}  chunk#{t['chunk_index']}  score={sc_s}")

    # -- integrity checks ----------------------------------------------------
    n_chunks_now = len(tvs._payload_store)
    n_docs_now = len({p["source"] for p in tvs._payload_store.values()})
    live_hash_after = _dir_hash(live_dir)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    print()
    print("=" * 92)
    print("INTEGRITY")
    print("-" * 92)
    print(f"  index reused without re-embedding:   {'YES' if reused else 'NO (rebuilt this run)'}")
    print(f"  manifest built_at:                   {manifest.get('built_at')}  "
          f"(embed {manifest.get('embed_elapsed_s')}s)")
    print(f"  corpus documents (unique sources):   {n_docs_now}   expected {EXPECTED_DOCS}   "
          f"{'OK' if n_docs_now == EXPECTED_DOCS else 'MISMATCH'}")
    print(f"  corpus chunks (payload store):       {n_chunks_now}  expected {EXPECTED_CHUNKS}  "
          f"{'OK' if n_chunks_now == EXPECTED_CHUNKS else 'MISMATCH'}")
    print(f"  live indices/ hash before:           {live_hash_before}")
    print(f"  live indices/ hash after:            {live_hash_after}")
    print(f"  live indices/ unchanged:             {'YES' if live_hash_after == live_hash_before else 'NO'}")
    print("=" * 92)

    ok = (reused is not None and n_docs_now == EXPECTED_DOCS
          and n_chunks_now == EXPECTED_CHUNKS and live_hash_after == live_hash_before)
    if not ok:
        print("HARD STOP: integrity check failed.", file=sys.stderr)
        sys.exit(4)

    RESULTS_PATH.write_text(json.dumps({
        "dataset": DATASET,
        "subset": SOURCE_TYPE,
        "top_k": TOP_K,
        "scoring": "document-level; hit@k = any retrieved chunk rank<=k in a gold doc",
        "corpus_docs": n_docs_now,
        "corpus_chunks": n_chunks_now,
        "questions_scored": len(rows),
        "questions_skipped_no_gold": skipped_no_gold,
        "questions_multi_gold": multi_gold,
        "index_reused": bool(reused),
        "manifest": manifest,
        "retrieval_config": {
            "embedding_model": settings.embedding_model,
            "embedding_dim": tvs.EMBEDDING_DIMS[settings.embedding_model],
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "turbovec_bit_width": 4,
            "rrf_k": 60,
            "arm_candidate_pool": TOP_K * 2,
            "filed_answer_boost": settings.filed_answer_boost,
            "authoritative_source_boost": settings.authoritative_source_boost,
            "allowlist": None,
        },
        "live_index_hash_before": live_hash_before,
        "live_index_hash_after": live_hash_after,
        "overall": overall,
        "per_question_type": per_type,
        "per_query": [
            {
                "qid": r["qid"], "qtype": r["qtype"], "n_gold": r["n_gold"],
                "gold_doc_ids": r["gold_doc_ids"],
                "ranks": {m: r["modes"][m]["rank"] for m in MODES},
                "retrieved": {m: r["modes"][m]["retrieved"] for m in MODES},
            }
            for r in rows
        ],
    }, indent=2), encoding="utf-8")
    print(f"\nResults saved to {RESULTS_PATH}")


def _smoke(questions: list[dict]) -> bool:
    """STAGE 1 proof: cached BM25 path == original BM25 path, exactly.

    Fixed, deterministic query set (first 8 confluence questions by question_id).
    Compares full result lists (doc ids, chunk_index, rounded scores, order) for
    the raw bm25 arm at top_k in {10, 20} and for the full hybrid_search()
    output (RRF depends on bm25 arm ordering). Then times both paths.
    """
    import timeit

    qs = sorted(questions, key=lambda q: q["question_id"])[:8]
    corpus_n = len(_searcher._bm25_corpus)
    print("=" * 92)
    print(f"STAGE 1 SMOKE TEST  --  BM25 corpus: {corpus_n} chunks")
    print(f"Fixed query set (first 8 confluence question_ids): {[q['question_id'] for q in qs]}")
    print("=" * 92)

    mismatches = 0

    print("\n[A] raw _bm25_search: original (rebuild/call) vs cached (reuse)")
    for q in qs:
        for tk in (10, 20):   # 20 = TOP_K*2, the pool hybrid_search asks its bm25 arm for
            orig = _ORIG_BM25_SEARCH(q["question"], tk, None)
            _BM25_CACHE.clear()
            cached = _cached_bm25_search(q["question"], tk, None)
            if orig == cached:
                top = orig[0]["score"] if orig else "n/a"
                print(f"  OK       {q['question_id']}  top_k={tk:<3} {len(orig):>2} results  top_score={top}")
            else:
                mismatches += 1
                print(f"  MISMATCH {q['question_id']}  top_k={tk}  "
                      f"len orig={len(orig)} cached={len(cached)}")
                for i, (x, y) in enumerate(zip(orig, cached)):
                    if x != y:
                        print(f"    first diff at rank {i}:\n      orig  ={x}\n      cached={y}")
                        break

    print("\n[B] full hybrid_search(): original bm25 arm vs cached bm25 arm")
    for q in qs:
        _searcher._bm25_search = _ORIG_BM25_SEARCH
        h_orig = hybrid_search(q["question"], top_k=TOP_K, allowlist=None)
        _searcher._bm25_search = _cached_bm25_search
        _BM25_CACHE.clear()
        h_cached = hybrid_search(q["question"], top_k=TOP_K, allowlist=None)
        if h_orig == h_cached:
            print(f"  OK       {q['question_id']}  {len(h_cached)} results")
        else:
            mismatches += 1
            print(f"  MISMATCH {q['question_id']}")
            for i, (x, y) in enumerate(zip(h_orig, h_cached)):
                if x != y:
                    print(f"    first diff at rank {i}:\n      orig  ={x}\n      cached={y}")
                    break

    print("\n[C] latency  (mean over N calls, top_k=20, same query, full corpus)")
    N = 25
    probe = qs[0]["question"]
    _searcher._bm25_search = _ORIG_BM25_SEARCH
    t_orig = timeit.timeit(lambda: _ORIG_BM25_SEARCH(probe, 20, None), number=N) / N
    _searcher._bm25_search = _cached_bm25_search
    _BM25_CACHE.clear()
    _cached_bm25_search(probe, 20, None)   # prime the cache (one build)
    t_cached = timeit.timeit(lambda: _cached_bm25_search(probe, 20, None), number=N) / N
    print(f"  uncached (BM25Okapi rebuilt per call): {t_orig * 1000:8.1f} ms/call")
    print(f"  cached   (BM25Okapi reused):           {t_cached * 1000:8.1f} ms/call")
    print(f"  speedup:                               {t_orig / t_cached:8.1f}x")
    calls = 228   # ~2 bm25 calls/question (bm25 mode + hybrid arm) * 114 questions
    print(f"  projected {calls} bm25 calls/114-q run:  "
          f"uncached ~{t_orig * calls:6.1f}s   cached ~{t_cached * calls + t_orig:6.1f}s "
          f"(1 build + {calls} reuses)")

    print("\n" + "=" * 92)
    print(f"SMOKE RESULT: {'PASS -- exact rank/score equivalence' if mismatches == 0 else f'FAIL -- {mismatches} mismatch(es)'}")
    print("=" * 92)
    return mismatches == 0


def main() -> None:
    force_rebuild = "--rebuild" in sys.argv or os.environ.get("RAG_BENCH_REBUILD") == "1"
    do_score = "--score" in sys.argv
    do_smoke = "--smoke" in sys.argv

    # -- NON-NEGOTIABLE: isolate before any get_index() call ---------
    live_dir = str(REPO_ROOT / settings.indices_dir)
    live_hash_before = _dir_hash(live_dir)

    tvs.settings.indices_dir = str(BENCH_INDEX_DIR)
    BENCH_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    _reset_state()

    dim = tvs.EMBEDDING_DIMS[settings.embedding_model]
    print(f"Live indices_dir:     {live_dir}")
    print(f"Live hash (before):   {live_hash_before}")
    print(f"Bench index dir:      {BENCH_INDEX_DIR}")
    print(f"Embedding model:      {settings.embedding_model}")
    print(f"Embedding dimension:  {dim}\n")

    docs, questions = _load_confluence_slice()
    print(f"Confluence docs: {len(docs)} | confluence questions: {len(questions)}\n")

    key = _manifest_key(docs)
    reused = _try_reuse(key, force_rebuild)
    if reused:
        print(f"REUSING persisted benchmark index (built {reused.get('built_at')}, "
              f"{reused.get('n_chunks')} chunks, original embed {reused.get('embed_elapsed_s')}s).\n")
        stats = {"chunks": reused["n_chunks"], "embedded": reused["n_chunks"],
                 "stored": reused["n_chunks"], "embed_elapsed_s": reused.get("embed_elapsed_s")}
    else:
        stats = _build(docs, key)

    live_hash_after_build = _dir_hash(live_dir)

    # -- Ingestion checkpoint report --------------------------------
    idx_files = ", ".join(sorted(p.name for p in BENCH_INDEX_DIR.iterdir()))
    print()
    print("=" * 78)
    print("CORPUS BUILD COMPLETE")
    print("=" * 78)
    print(f"Documents ingested:        {len(docs)}")
    print(f"Chunks created:            {stats['chunks']}")
    print(f"Chunks embedded:           {stats['embedded']}")
    print(f"Chunks stored in index:    {stats['stored']}")
    print(f"Index location:            {BENCH_INDEX_DIR}")
    print(f"  files:                   {idx_files}")
    print(f"Embedding model:           {settings.embedding_model}")
    print(f"Embedding dimension:       {dim}")
    if reused:
        print(f"Embedding time:            reused (original build: {stats['embed_elapsed_s']}s)")
    else:
        secs = stats["embed_elapsed_s"]
        print(f"Embedding time:            {secs:.1f}s ({secs / 60:.1f} min)")
    print(f"Reusable across runs:       YES  (fixed dir + manifest.json; --rebuild forces fresh)")
    print(f"Live indices/ hash before: {live_hash_before}")
    print(f"Live indices/ hash after:  {live_hash_after_build}")
    print(f"Live index unchanged:      {'YES' if live_hash_after_build == live_hash_before else 'NO -- ABORT'}")
    print("=" * 78)

    if live_hash_after_build != live_hash_before:
        print("HARD STOP: live indices/ changed during build!", file=sys.stderr)
        sys.exit(3)

    if do_smoke:
        print()
        ok = _smoke(questions)
        if not ok:
            sys.exit(5)

    if not do_score:
        if not do_smoke:
            print("\nStopping before recall evaluation (per instruction).")
            print("Re-run with --score to evaluate using the persisted index.")
        return

    print()
    _score(docs, questions, live_hash_before, live_dir, reused)


if __name__ == "__main__":
    main()
