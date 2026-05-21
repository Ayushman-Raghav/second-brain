"""
Tests for app/evaluation/benchmarks.py and app/evaluation/benchmark_runner.py.

All tests are pure-Python / in-memory — no LLM calls, no disk I/O from test code.
"""
import json
import pytest

from app.evaluation.benchmarks import (
    CitationCorrectness,
    FaithfulnessScore,
    HallucinationRate,
    LatencyTracker,
    RetrievalRecall,
)
from app.evaluation.benchmark_runner import BenchmarkResult, BenchmarkRunner


# ── Fixtures ──────────────────────────────────────────────────────────────────

CHUNKS_REDIS = [
    {"text": "The server stores data in PostgreSQL database.", "source": "arch.pdf", "chunk_index": 0},
    {"text": "Redis handles session caching for the application.", "source": "arch.pdf", "chunk_index": 1},
]

CHUNKS_POLICY = [
    {"text": "The refund policy allows returns within ninety days.", "source": "policy.pdf", "chunk_index": 0},
    {"text": "Exceptions require written approval from the manager.", "source": "policy.pdf", "chunk_index": 1},
]


# ── RetrievalRecall ───────────────────────────────────────────────────────────

def test_recall_all_relevant_in_top_k():
    # All relevant chunks appear in top-3; expect perfect recall
    recalled = RetrievalRecall.at_k(
        retrieved_ids=[0, 1, 2, 3, 4],
        relevant_ids=[0, 1],
        k=3,
    )
    assert recalled == 1.0


def test_recall_identifies_missing_relevant_chunks():
    # Top-3 retrieved are [0,1,2]; chunk 3 is relevant but missing → recall = 0.5
    recalled = RetrievalRecall.at_k(
        retrieved_ids=[0, 1, 2, 3, 4],
        relevant_ids=[0, 3],
        k=3,
    )
    assert recalled == 0.5


def test_recall_zero_when_no_relevant_in_top_k():
    recalled = RetrievalRecall.at_k(
        retrieved_ids=[0, 1, 2],
        relevant_ids=[5, 6],
        k=3,
    )
    assert recalled == 0.0


def test_recall_empty_relevant_returns_zero():
    # Undefined recall — return 0.0 as a safe sentinel
    assert RetrievalRecall.at_k([0, 1, 2], [], k=3) == 0.0


def test_recall_k_larger_than_retrieved():
    # k=10 but only 3 items retrieved — should not raise
    recalled = RetrievalRecall.at_k([0, 1, 2], [0, 2], k=10)
    assert recalled == 1.0


# ── CitationCorrectness ───────────────────────────────────────────────────────

def test_citation_correctness_all_valid():
    chunks = [{"text": "A"}, {"text": "B"}, {"text": "C"}]
    assert CitationCorrectness.score(["chunk_1", "chunk_3"], chunks) == 1.0


def test_citation_correctness_out_of_range():
    chunks = [{"text": "A"}, {"text": "B"}]
    # chunk_3 doesn't exist (only 2 chunks)
    score = CitationCorrectness.score(["chunk_1", "chunk_3"], chunks)
    assert score == 0.5


def test_citation_correctness_all_invalid():
    chunks = [{"text": "A"}]
    assert CitationCorrectness.score(["chunk_99"], chunks) == 0.0


def test_citation_correctness_empty_citations():
    assert CitationCorrectness.score([], [{"text": "A"}]) == 1.0


def test_citation_correctness_malformed():
    chunks = [{"text": "A"}]
    assert CitationCorrectness.score(["not_a_chunk", "chunk_abc"], chunks) == 0.0


# ── FaithfulnessScore ─────────────────────────────────────────────────────────

def test_faithfulness_perfect_match():
    chunks = [{"text": "The server stores data in PostgreSQL database."}]
    answer = "The server stores data in PostgreSQL database."
    score = FaithfulnessScore.score(answer, chunks)
    assert score == 1.0


def test_faithfulness_drops_when_answer_contradicts_sources():
    chunks = [{"text": "The server stores data in PostgreSQL database."}]
    grounded_answer = "The server stores data in PostgreSQL database."
    contradicting_answer = "The server stores data in MongoDB and uses MySQL for backups."

    score_grounded = FaithfulnessScore.score(grounded_answer, chunks)
    score_contradicting = FaithfulnessScore.score(contradicting_answer, chunks)

    assert score_grounded > score_contradicting, (
        f"Grounded answer ({score_grounded}) should outscore contradicting answer ({score_contradicting})"
    )


def test_faithfulness_empty_sources_returns_zero():
    assert FaithfulnessScore.score("Some answer text here.", []) == 0.0


def test_faithfulness_empty_answer_returns_one():
    chunks = [{"text": "Some source text."}]
    assert FaithfulnessScore.score("", chunks) == 1.0


def test_faithfulness_partial_overlap():
    chunks = [{"text": "The policy covers refunds and returns within ninety days."}]
    answer = "The policy covers refunds. Additionally, data is encrypted at rest."
    score = FaithfulnessScore.score(answer, chunks)
    # "encrypted" and "rest" are not in sources → score should be < 1.0
    assert 0.0 < score < 1.0


# ── HallucinationRate ─────────────────────────────────────────────────────────

def test_hallucination_rate_zero_when_fully_grounded():
    chunks = [{"text": "The system requires authentication before access."}]
    answer = "The system requires authentication before access."
    rate = HallucinationRate.score(answer, chunks, source_type="authoritative")
    assert rate == 0.0


def test_hallucination_rate_higher_for_generated_than_authoritative():
    chunks = [{"text": "The deadline expires after thirty days of purchase."}]
    answer = "The expiration happens after sixty days, based on subscription terms."

    rate_authoritative = HallucinationRate.score(answer, chunks, source_type="authoritative")
    rate_generated = HallucinationRate.score(answer, chunks, source_type="generated")

    assert rate_generated > rate_authoritative, (
        f"Generated ({rate_generated}) should have higher hallucination rate "
        f"than authoritative ({rate_authoritative})"
    )


def test_hallucination_rate_generated_higher_than_distilled():
    chunks = [{"text": "Access control uses role-based permissions."}]
    answer = "Access is controlled through OAuth tokens and IP allowlists."

    assert (
        HallucinationRate.score(answer, chunks, "generated")
        > HallucinationRate.score(answer, chunks, "distilled")
    )


def test_hallucination_rate_clamped_to_one():
    chunks = [{"text": "abc"}]
    answer = "completely unrelated content with many different words here today"
    rate = HallucinationRate.score(answer, chunks, source_type="generated")
    assert rate <= 1.0


# ── LatencyTracker ────────────────────────────────────────────────────────────

def test_latency_tracker_empty_summary():
    tracker = LatencyTracker()
    summary = tracker.summary()
    assert summary["total_queries"] == 0
    assert summary["avg_latency_ms"] == 0.0
    assert summary["by_complexity"] == {}


def test_latency_tracker_summary_breaks_down_by_complexity():
    tracker = LatencyTracker()
    tracker.record("simple", 200.0)
    tracker.record("simple", 400.0)
    tracker.record("medium", 800.0)
    tracker.record("complex", 2500.0)

    summary = tracker.summary()

    assert summary["total_queries"] == 4
    assert summary["avg_latency_ms"] == pytest.approx(975.0, rel=1e-3)

    simple = summary["by_complexity"]["simple"]
    assert simple["count"] == 2
    assert simple["avg_latency_ms"] == pytest.approx(300.0, rel=1e-3)
    assert simple["min_latency_ms"] == 200.0
    assert simple["max_latency_ms"] == 400.0

    medium = summary["by_complexity"]["medium"]
    assert medium["count"] == 1
    assert medium["avg_latency_ms"] == pytest.approx(800.0, rel=1e-3)

    complex_ = summary["by_complexity"]["complex"]
    assert complex_["count"] == 1
    assert complex_["avg_latency_ms"] == pytest.approx(2500.0, rel=1e-3)


def test_latency_tracker_reset():
    tracker = LatencyTracker()
    tracker.record("simple", 100.0)
    tracker.reset()
    assert tracker.summary()["total_queries"] == 0


# ── BenchmarkRunner ───────────────────────────────────────────────────────────

def test_benchmark_runner_returns_result(tmp_path):
    runner = BenchmarkRunner(output_path=str(tmp_path / "bm.jsonl"))
    response = {
        "response": "The server stores data in PostgreSQL database.",
        "citations": ["chunk_1"],
    }
    result = runner.run(
        query="Where is data stored?",
        response=response,
        retrieved_chunks=CHUNKS_REDIS,
        latency_ms=350.0,
        complexity="simple",
        source_type="generated",
    )
    assert isinstance(result, BenchmarkResult)
    assert 0.0 <= result.recall_at_5 <= 1.0
    assert 0.0 <= result.citation_correctness <= 1.0
    assert 0.0 <= result.faithfulness <= 1.0
    assert 0.0 <= result.hallucination_rate <= 1.0
    assert result.latency_ms == pytest.approx(350.0, rel=1e-3)
    assert result.complexity_tier == "simple"


def test_benchmark_runner_persists_to_jsonl(tmp_path):
    out = tmp_path / "bm.jsonl"
    runner = BenchmarkRunner(output_path=str(out))
    response = {"response": "The refund policy allows returns.", "citations": ["chunk_1"]}
    runner.run(
        query="What is the refund policy?",
        response=response,
        retrieved_chunks=CHUNKS_POLICY,
        latency_ms=500.0,
        complexity="medium",
    )
    runner.run(
        query="Who approves exceptions?",
        response={"response": "The manager approves exceptions.", "citations": ["chunk_2"]},
        retrieved_chunks=CHUNKS_POLICY,
        latency_ms=600.0,
        complexity="medium",
    )

    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert record["complexity_tier"] == "medium"
    assert "recall_at_5" in record
    assert "faithfulness" in record


def test_benchmark_runner_persist_failure_does_not_raise():
    # Unwritable path → _persist's try/except should absorb the error
    runner = BenchmarkRunner(output_path="/nonexistent_dir/bm.jsonl")
    response = {"response": "Some answer.", "citations": []}
    # Should not raise even when persist fails
    result = runner.run("q", response, CHUNKS_REDIS, 100.0)
    assert result is not None


def test_benchmark_runner_full_citation_valid():
    runner = BenchmarkRunner(output_path="/dev/null")
    response = {"response": "Data in PostgreSQL.", "citations": ["chunk_1", "chunk_2"]}
    result = runner.run("q", response, CHUNKS_REDIS, 200.0, complexity="complex")
    assert result.citation_correctness == 1.0  # both chunk_1 and chunk_2 exist


def test_benchmark_runner_invalid_citation_lowers_correctness():
    runner = BenchmarkRunner(output_path="/dev/null")
    response = {
        "response": "Data in PostgreSQL.",
        "citations": ["chunk_1", "chunk_99"],  # chunk_99 doesn't exist
    }
    result = runner.run("q", response, CHUNKS_REDIS, 200.0)
    assert result.citation_correctness == 0.5
