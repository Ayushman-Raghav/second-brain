"""
Benchmark report: reads benchmarks.jsonl and returns per-metric averages,
per-complexity-tier breakdown, and recent trend.

Exposed as GET /api/v1/benchmarks.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from fastapi import APIRouter, Query

from app.evaluation.benchmark_runner import DEFAULT_BENCHMARK_PATH, get_latency_summary

router = APIRouter(prefix="/benchmarks", tags=["Benchmarks"])

_SCORE_FIELDS = (
    "recall_at_5",
    "citation_correctness",
    "faithfulness",
    "hallucination_rate",
    "latency_ms",
)


def _load(path: str = DEFAULT_BENCHMARK_PATH) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    records: list[dict] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _avg(records: list[dict], field: str) -> float:
    values = [r.get(field) for r in records if r.get(field) is not None]
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def build_report(
    path: str = DEFAULT_BENCHMARK_PATH,
    last_n: int | None = None,
) -> dict:
    records = _load(path)

    # Trend slice (newest last in file, so take the tail)
    trend_records = records[-last_n:] if last_n and records else records

    if not records:
        return {
            "total_benchmarks": 0,
            "averages": {f: 0.0 for f in _SCORE_FIELDS},
            "by_complexity": {},
            "trend": [],
            "latency": get_latency_summary(),
        }

    averages = {f: _avg(records, f) for f in _SCORE_FIELDS}

    by_tier: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_tier[r.get("complexity_tier", "unknown")].append(r)

    by_complexity = {
        tier: {
            "count": len(tier_records),
            **{f: _avg(tier_records, f) for f in _SCORE_FIELDS},
        }
        for tier, tier_records in by_tier.items()
    }

    trend = [
        {
            k: v for k, v in r.items()
            if k in {"timestamp", "complexity_tier", *_SCORE_FIELDS}
        }
        for r in trend_records
    ]

    return {
        "total_benchmarks": len(records),
        "averages": averages,
        "by_complexity": by_complexity,
        "trend": trend,
        "latency": get_latency_summary(),
    }


@router.get("")
def get_benchmarks(
    last_n: int = Query(default=100, ge=1, le=10_000),
):
    """Return benchmark report: per-metric averages, complexity-tier breakdown, trend."""
    return build_report(last_n=last_n)
