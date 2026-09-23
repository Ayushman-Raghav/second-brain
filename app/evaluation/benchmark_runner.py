"""
BenchmarkRunner: compute all five evaluation metrics after each pipeline run
and persist results to a newline-delimited JSON file for trend analysis.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

from app.evaluation.benchmarks import (
    CitationCorrectness,
    FaithfulnessScore,
    HallucinationRate,
    LatencyTracker,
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


class BenchmarkRunner:
    def __init__(self, output_path: str = DEFAULT_BENCHMARK_PATH) -> None:
        self._path = output_path

    def run(
        self,
        query: str,
        response: dict,
        retrieved_chunks: list[dict],
        latency_ms: float,
        complexity: str = "medium",
        source_type: str = "generated",
    ) -> BenchmarkResult:
        answer = response.get("response", "") or response.get("answer", "")
        citations = response.get("citations", [])

        citation_score = CitationCorrectness.score(citations, retrieved_chunks)
        faithfulness = FaithfulnessScore.score(answer, retrieved_chunks)
        hallucination = HallucinationRate.score(answer, retrieved_chunks)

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
        self._persist(result)
        logger.info(
            f"Benchmark: citation={citation_score} "
            f"faithfulness={faithfulness} hallucination={hallucination} "
            f"latency={latency_ms:.0f}ms complexity={complexity}"
        )
        return result

    def _persist(self, result: BenchmarkResult) -> None:
        try:
            with Path(self._path).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(result)) + "\n")
        except Exception as exc:
            logger.warning(f"Benchmark persist skipped: {exc}")

    def latency_summary(self) -> dict:
        return _latency_tracker.summary()


# Module-level default runner used by the orchestrator
_runner = BenchmarkRunner()


def run_benchmarks(
    query: str,
    response: dict,
    retrieved_chunks: list[dict],
    latency_ms: float,
    complexity: str = "medium",
    source_type: str = "generated",
) -> BenchmarkResult:
    return _runner.run(
        query=query,
        response=response,
        retrieved_chunks=retrieved_chunks,
        latency_ms=latency_ms,
        complexity=complexity,
        source_type=source_type,
    )


def get_latency_summary() -> dict:
    return _runner.latency_summary()
