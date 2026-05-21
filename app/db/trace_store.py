"""
In-memory observability trace store.

Stores the last MAX_ENTRIES pipeline results so the dashboard can display
recent queries, pass rates, and score trends without a persistent database.
Thread-safe for the single-process FastAPI server.
"""

from __future__ import annotations

import threading
from collections import Counter
from datetime import datetime, timezone
from typing import Any

MAX_ENTRIES = 500

_lock = threading.Lock()
_traces: list[dict] = []


def log_trace(query: str, result: dict) -> None:
    """Extract and store one pipeline result. Drops the oldest when full."""
    trace_events: list[dict] = result.get("trace", [])
    attempt_count = max((e.get("attempt", 1) for e in trace_events), default=1)

    scores: dict = (result.get("evaluation") or {}).get("scores") or {}

    entry: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "answer": result.get("answer", ""),
        "confidence": result.get("confidence", 0.0),
        "passed": result.get("passed", False),
        "failure_flag": result.get("failure_flag", True),
        "verdict": (result.get("evaluation") or {}).get("verdict", "UNKNOWN"),
        "grounding": scores.get("grounding", 0.0),
        "hallucination": scores.get("hallucination", 0.0),
        "source_coverage": scores.get("source_coverage", 0.0),
        "chunks_used": result.get("chunks_used", 0),
        "attempt_count": attempt_count,
        "source_provenance": result.get("source_provenance", []),
    }

    with _lock:
        _traces.append(entry)
        if len(_traces) > MAX_ENTRIES:
            del _traces[0]


def get_traces(limit: int = 100) -> list[dict]:
    """Return the most recent *limit* traces, newest first."""
    with _lock:
        return list(reversed(_traces[-limit:]))


def get_stats() -> dict:
    """Return aggregate stats across all stored traces."""
    with _lock:
        snapshot = list(_traces)

    total = len(snapshot)
    if total == 0:
        return {
            "total_queries": 0,
            "pass_rate": 0.0,
            "avg_confidence": 0.0,
            "avg_attempts": 0.0,
            "avg_grounding": 0.0,
            "avg_hallucination": 0.0,
            "top_sources": [],
        }

    passed = sum(1 for t in snapshot if t["passed"])
    source_counts: Counter = Counter()
    for t in snapshot:
        for src in t.get("source_provenance", []):
            source_counts[src] += 1

    return {
        "total_queries": total,
        "pass_rate": round(passed / total, 4),
        "avg_confidence": round(sum(t["confidence"] for t in snapshot) / total, 4),
        "avg_attempts": round(sum(t["attempt_count"] for t in snapshot) / total, 4),
        "avg_grounding": round(sum(t["grounding"] for t in snapshot) / total, 4),
        "avg_hallucination": round(sum(t["hallucination"] for t in snapshot) / total, 4),
        "top_sources": [
            {"source": src, "count": cnt}
            for src, cnt in source_counts.most_common(10)
        ],
    }
