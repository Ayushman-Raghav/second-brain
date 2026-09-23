"""
Standalone latency profiling script for the second-brain RAG pipeline.
DIAGNOSTIC ONLY. Not committed. Not production code.

Redirects settings.indices_dir to a scratch copy of the live index before
anything reads it, so run_pipeline()'s own side effects (hot_cache write,
filed-answer checkpoint writes) never touch the live indices/ directory.
Live indices/ is only ever copied FROM, never opened for write. See the
accompanying report for why this redirect exists.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.config import settings  # noqa: E402

# ---- redirect indices_dir to a scratch copy BEFORE any index state loads ----
_scratch_dir = tempfile.mkdtemp(prefix="latency_baseline_")
_live_indices = REPO_ROOT / settings.indices_dir
if _live_indices.exists():
    for f in _live_indices.iterdir():
        if f.is_file():
            shutil.copy2(f, Path(_scratch_dir) / f.name)
settings.indices_dir = _scratch_dir
print(f"[setup] indices_dir redirected: {_live_indices} (read-only copy) -> {_scratch_dir}")

from app.agents import orchestrator  # noqa: E402
from app.retrieval import searcher  # noqa: E402
from app.db import turbovec_store  # noqa: E402
from app.auth import permissions  # noqa: E402
from app.db.turbovec_store import get_index  # noqa: E402

get_index()

TEST_USER = "latency_probe_user"
QUERIES = [
    "What is the architecture of the ingestion pipeline?",
    "How does RBAC enforcement work in turbovec?",
    "What connectors are supported?",
    "What are the known limitations of the system?",
    "How does the evaluator detect hallucinations?",
]

TIMINGS: list[dict] = []
_call_counters: dict[str, int] = {}
_current_query_idx = -1


def _record(name: str, ms: float) -> None:
    _call_counters[name] = _call_counters.get(name, 0) + 1
    TIMINGS.append({
        "query_idx": _current_query_idx,
        "component": name,
        "ms": round(ms, 3),
        "call_index": _call_counters[name],
    })


def _wrap_sync(fn, name):
    def wrapper(*a, **kw):
        t0 = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            _record(name, (time.perf_counter() - t0) * 1000)
    return wrapper


def _wrap_async(fn, name):
    async def wrapper(*a, **kw):
        t0 = time.perf_counter()
        try:
            return await fn(*a, **kw)
        finally:
            _record(name, (time.perf_counter() - t0) * 1000)
    return wrapper


# Patch at the point of use (each module bound these names locally at import
# time via `from x import y` — patching the definition site is invisible here).
searcher.embed_query = _wrap_sync(searcher.embed_query, "embed")
searcher._bm25_search = _wrap_sync(searcher._bm25_search, "bm25")
searcher.search_vectors = _wrap_sync(searcher.search_vectors, "vector_search")
permissions.get_allowed_chunk_ids = _wrap_sync(permissions.get_allowed_chunk_ids, "rbac")
orchestrator.run_generator = _wrap_async(orchestrator.run_generator, "generator")
orchestrator.run_evaluator = _wrap_async(orchestrator.run_evaluator, "evaluator")


def _seed_bm25_from_payload_store() -> int:
    """BM25 corpus isn't persisted/reloaded anywhere — seed it from the
    (copied) payload store so bm25 timing reflects real corpus size instead
    of the permanently-empty-on-cold-start default."""
    turbovec_store.get_index()  # loads copied main.tvim + payload.json
    chunks = [
        {
            "text": p["text"],
            "source": p["source"],
            "chunk_index": p["chunk_index"],
            "source_type": p.get("source_type", "document"),
        }
        for p in turbovec_store._payload_store.values()
    ]
    searcher.update_bm25_corpus(chunks)
    return len(chunks)


async def _run_query(idx: int, query: str) -> dict:
    global _current_query_idx
    _current_query_idx = idx
    start = len(TIMINGS)
    t0 = time.perf_counter()
    error = None
    result = None
    try:
        result = await orchestrator.run_pipeline(query, user_id=TEST_USER)
    except Exception:
        error = traceback.format_exc()
    total_ms = (time.perf_counter() - t0) * 1000

    my_timings = TIMINGS[start:]

    def _sum(name):
        return round(sum(t["ms"] for t in my_timings if t["component"] == name), 3)

    gen_calls = sum(1 for t in my_timings if t["component"] == "generator")

    return {
        "query_idx": idx,
        "query": query,
        "total_ms": round(total_ms, 3),
        "embed_ms": _sum("embed"),
        "bm25_ms": _sum("bm25"),
        "rbac_ms": _sum("rbac"),
        "vector_ms": _sum("vector_search"),
        "generator_ms": _sum("generator"),
        "evaluator_ms": _sum("evaluator"),
        "retries": max(gen_calls - 1, 0),
        "verdict": ((result or {}).get("evaluation") or {}).get("verdict", "ERROR") if result else "ERROR",
        "error": error,
    }


COLS = [
    ("Query", None, 6),
    ("Total ms", "total_ms", 9),
    ("Embed", "embed_ms", 8),
    ("BM25", "bm25_ms", 8),
    ("RBAC", "rbac_ms", 8),
    ("Vector", "vector_ms", 8),
    ("Gen", "generator_ms", 9),
    ("Eval", "evaluator_ms", 9),
    ("Retries", "retries", 7),
]


def _fmt_row(label: str, values: dict) -> str:
    parts = [f"{label:<{COLS[0][2]}}"]
    for _, key, width in COLS[1:]:
        parts.append(f"{values[key]:<{width}}")
    return " | ".join(parts)


def _print_table(rows: list[dict]) -> None:
    header_line = " | ".join(f"{h:<{w}}" for h, _, w in COLS)
    print(header_line)
    print("-" * len(header_line))
    for r in rows:
        label = f"Q{r['query_idx']}" + ("*" if r["error"] else "")
        print(_fmt_row(label, r))
    n = len(rows)
    avg_row = {key: round(sum(r[key] for r in rows) / n, 2) for _, key, _ in COLS[1:]}
    print(_fmt_row("AVG", avg_row))
    if any(r["error"] for r in rows):
        print("\n* = query raised an exception; row reflects partial timings only.")


async def main() -> None:
    n_docs = _seed_bm25_from_payload_store()
    print(f"[setup] BM25 corpus seeded from payload store: {n_docs} chunks")
    print(f"[setup] turbovec index size: {len(turbovec_store.get_index())} vectors")

    rows = []
    for idx, q in enumerate(QUERIES, start=1):
        print(f"[run] Q{idx}: {q!r}")
        row = await _run_query(idx, q)
        if row["error"]:
            print(f"[error] Q{idx} failed:\n{row['error']}")
        rows.append(row)

    print()
    _print_table(rows)

    out_path = REPO_ROOT / "benchmarks" / "results" / "latency_baseline_results.json"
    out_path.write_text(json.dumps({
        "test_user": TEST_USER,
        "corpus_chunks": n_docs,
        "rows": rows,
        "raw_timings": TIMINGS,
    }, indent=2), encoding="utf-8")
    print(f"\n[done] wrote {out_path}")

    shutil.rmtree(_scratch_dir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
