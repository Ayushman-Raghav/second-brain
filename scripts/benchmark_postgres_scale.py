"""
Benchmark: Postgres connector ingestion + RBAC correctness/performance at
scale, calling the retrieval layer directly — the same direct-call pattern
tests/auth/test_permissions.py already uses. No server, no LLM API keys
needed; the only real dependency is the local embedding model.

Uses an isolated, temporary indices_dir so this run never touches (or
overwrites) the real indices/ directory the running app depends on.

Usage:
    python scripts/benchmark_postgres_scale.py
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Suppress per-chunk/per-query DEBUG logging — harmless at 1k docs, unusable
# noise at 10k/100k.
logger.remove()
logger.add(sys.stderr, level="WARNING")

import psycopg2

from app.config import settings
import app.db.turbovec_store as tvs
from app.db.turbovec_store import upsert_chunks
from app.ingestion.postgres_connector import ingest as postgres_ingest
from app.ingestion.chunker import chunk_text
from app.ingestion.embedder import embed_texts
from app.ingestion.file_connector import stable_chunk_id
from app.auth.permissions import get_allowed_chunk_ids
from app.retrieval.searcher import hybrid_search, update_bm25_corpus, clear_bm25_corpus

QUERIES = ["quarterly roadmap status", "incident postmortem summary"]


def _ground_truth_doc_ids(conn, user_id: int) -> set[int]:
    cur = conn.cursor()
    cur.execute("SELECT document_id FROM document_access WHERE user_id = %s", (user_id,))
    return {row[0] for row in cur.fetchall()}


def main() -> None:
    if not settings.database_url:
        print("DATABASE_URL is not set.", file=sys.stderr)
        sys.exit(1)

    # Isolate this run to a throwaway indices_dir — never touch the real one.
    bench_dir = tempfile.mkdtemp(prefix="pg_benchmark_")
    tvs.settings.indices_dir = bench_dir
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    clear_bm25_corpus()
    print(f"Isolated indices_dir: {bench_dir}\n")

    conn = psycopg2.connect(settings.database_url)

    # ── Ingest ────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    pg_chunks = postgres_ingest({"database_url": settings.database_url})
    ingest_elapsed = time.perf_counter() - t0
    print(f"Ingested {len(pg_chunks)} document rows in {ingest_elapsed:.2f}s")

    # ── Chunk + embed ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    all_sub: list[dict] = []
    for pg in pg_chunks:
        for sc in chunk_text(pg["content"], pg["source"]):
            sc["source_type"] = pg["source_type"]
            sc["file_type"] = "postgres"
            sc["postgres_meta"] = {**pg["metadata"], "members": pg["members"]}
            all_sub.append(sc)

    vectors = embed_texts([c["text"] for c in all_sub])
    for i, sc in enumerate(all_sub):
        sc["id"] = stable_chunk_id(sc["source"], sc["chunk_index"])
        sc["vector"] = vectors[i]
    embed_elapsed = time.perf_counter() - t0
    per_chunk_ms = (embed_elapsed / len(all_sub)) * 1000 if all_sub else 0.0
    print(
        f"Chunked into {len(all_sub)} chunks + embedded in {embed_elapsed:.2f}s "
        f"({per_chunk_ms:.2f}ms/chunk)"
    )

    # ── Upsert into turbovec ──────────────────────────────────────────
    t0 = time.perf_counter()
    stored = upsert_chunks(all_sub)
    update_bm25_corpus([
        {
            "text": c["text"], "source": c["source"], "chunk_index": c["chunk_index"],
            "source_type": c["source_type"],
        }
        for c in all_sub
    ])
    upsert_elapsed = time.perf_counter() - t0
    print(f"Upserted {stored} chunks into turbovec in {upsert_elapsed:.2f}s\n")

    # ── Pick 3 users spanning narrow -> broad access ─────────────────
    cur = conn.cursor()
    cur.execute("SELECT id FROM users")
    all_user_ids = [row[0] for row in cur.fetchall()]

    truth_by_user = {uid: _ground_truth_doc_ids(conn, uid) for uid in all_user_ids}
    ranked = sorted(all_user_ids, key=lambda uid: len(truth_by_user[uid]))
    picked = [
        ("narrowest access", ranked[0]),
        ("mid access", ranked[len(ranked) // 2]),
        ("broadest access", ranked[-1]),
    ]

    # doc_id -> one representative chunk_id, to translate allowlists back to doc ids.
    # Every sub-chunk of a document shares the same postgres_meta.members, so
    # checking one representative chunk per document is sufficient.
    doc_to_chunk: dict[int, int] = {}
    for pg in pg_chunks:
        doc_id = int(pg["source"].rsplit("/", 1)[-1])
        chunk_ids = tvs._source_to_ids.get(pg["source"], set())
        if chunk_ids:
            doc_to_chunk[doc_id] = next(iter(chunk_ids))

    print(f"{'user':<8}{'category':<20}{'expected_docs':<16}{'allowlist_ms':<15}{'avg_search_ms':<16}{'result'}")

    retrieval_times: list[float] = []
    results_summary: list[tuple[str, int, bool, int, int]] = []

    for label, uid in picked:
        t0 = time.perf_counter()
        allowlist = get_allowed_chunk_ids(str(uid))
        allow_elapsed_ms = (time.perf_counter() - t0) * 1000

        allowed_set = allowlist or set()
        allowed_doc_ids = {doc_id for doc_id, cid in doc_to_chunk.items() if cid in allowed_set}
        expected = truth_by_user[uid]
        correct = allowed_doc_ids == expected
        results_summary.append((label, uid, correct, len(expected), len(allowed_doc_ids)))

        search_times_ms = []
        for q in QUERIES:
            t1 = time.perf_counter()
            hybrid_search(q, top_k=5, allowlist=allowlist)
            search_times_ms.append((time.perf_counter() - t1) * 1000)
        avg_search_ms = sum(search_times_ms) / len(search_times_ms)
        retrieval_times.append(avg_search_ms)

        print(
            f"{uid:<8}{label:<20}{len(expected):<16}{allow_elapsed_ms:<15.2f}"
            f"{avg_search_ms:<16.2f}{'PASS' if correct else 'FAIL'}"
        )

    conn.close()

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Ingestion time:          {ingest_elapsed:.3f}s")
    print(f"Embedding time:          {embed_elapsed:.3f}s  ({per_chunk_ms:.2f}ms/chunk)")
    print(f"Upsert time:             {upsert_elapsed:.3f}s")
    print(f"Avg retrieval time:      {sum(retrieval_times) / len(retrieval_times):.2f}ms")
    print("-" * 70)
    for label, uid, correct, exp_n, got_n in results_summary:
        print(
            f"  user {uid} ({label}): expected {exp_n} docs, got {got_n} docs "
            f"-> {'PASS' if correct else 'FAIL'}"
        )
    all_pass = all(r[2] for r in results_summary)
    print("-" * 70)
    print(f"RBAC correctness: {'ALL PASS' if all_pass else 'SOME FAILED'}")


if __name__ == "__main__":
    main()
