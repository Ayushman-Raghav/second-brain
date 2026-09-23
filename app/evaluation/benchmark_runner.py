"""
run_benchmarks: compute evaluation metrics after each pipeline run
and persist results to a newline-delimited JSON file for trend analysis.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

from app.evaluation.benchmarks import (
    LatencyTracker,
    citation_correctness,
    faithfulness_score,
    hallucination_rate,
)

DEFAULT_BENCHMARK_PATH = "benchmarks.jsonl"

# Module-level tracker — accumulates across all requests in this process
_latency_tracker = LatencyTracker()


@dataclass
class BenchmarkResult:
    timestamp: str
    query: str
    complexity_tier: str
    citation_correctness: float
    faithfulness: float
    hallucination_rate: float
    latency_ms: float


def run_benchmarks(
    query: str,
    response: dict,
    retrieved_chunks: list[dict],
    latency_ms: float,
    complexity: str = "medium",
    output_path: str = DEFAULT_BENCHMARK_PATH,
) -> BenchmarkResult:
    answer = response.get("response", "") or response.get("answer", "")
    citations = response.get("citations", [])

    citation_score = citation_correctness(citations, retrieved_chunks)
    faithfulness = faithfulness_score(answer, retrieved_chunks)
    hallucination = hallucination_rate(answer, retrieved_chunks)

    _latency_tracker.record(complexity, latency_ms)

    result = BenchmarkResult(
        timestamp=datetime.now(timezone.utc).isoformat(),
        query=query,
        complexity_tier=complexity,
        citation_correctness=citation_score,
        faithfulness=faithfulness,
        hallucination_rate=hallucination,
        latency_ms=round(latency_ms, 2),
    )
    try:
        with Path(output_path).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(result)) + "\n")
    except Exception as exc:
        logger.warning(f"Benchmark persist skipped: {exc}")
    logger.info(
        f"Benchmark: citation={citation_score} "
        f"faithfulness={faithfulness} hallucination={hallucination} "
        f"latency={latency_ms:.0f}ms complexity={complexity}"
    )
    return result


def get_latency_summary() -> dict:
    return _latency_tracker.summary()
