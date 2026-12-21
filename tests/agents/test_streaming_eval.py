"""run_streaming_pipeline must evaluate the streamed answer before the
stream closes, and retry (same 3-attempt ceiling) when it FAILs."""
import json
from unittest.mock import AsyncMock, patch

import pytest

import app.db.turbovec_store as tvs
from app.agents.orchestrator import MAX_RETRIES, run_streaming_pipeline
from app.retrieval.searcher import clear_bm25_corpus

MOCK_PLAN = {
    "expanded_query": "test expanded",
    "success_criteria": "Answer the question.",
    "token_budget": 500,
    "complexity": "simple",
    "permitted_scopes": [],
}
MOCK_CHUNKS = [{"text": "Fact A.", "source": "doc.pdf", "chunk_index": 0}]
STREAMED = {
    "response": "Invented claim.",
    "citations": [],
    "confidence": 0.4,
    "needs_retrieval": False,
    "retrieval_hint": "",
}
RETRIED = {
    "response": "Fact A [chunk_1].",
    "citations": ["chunk_1"],
    "confidence": 0.9,
    "needs_retrieval": False,
    "retrieval_hint": "",
}
EVAL_PASS = {
    "verdict": "PASS",
    "scores": {"grounding": 0.9, "source_coverage": 1, "rbac_compliance": True, "hallucination": 1.0},
    "critique": "",
    "fix_instruction": "",
}
EVAL_FAIL = {
    "verdict": "FAIL",
    "scores": {"grounding": 0.2, "source_coverage": 0, "rbac_compliance": True, "hallucination": 0.0},
    "critique": "Not grounded.",
    "fix_instruction": "Cite chunks.",
}


@pytest.fixture(autouse=True)
def reset_stores(monkeypatch, tmp_path):
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    monkeypatch.setattr(tvs.settings, "indices_dir", str(tmp_path))
    monkeypatch.setattr(tvs.settings, "demo_mode", True)  # no filed-answer ingest
    clear_bm25_corpus()
    yield
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    clear_bm25_corpus()


async def _fake_stream(*_args, **_kwargs):
    yield "Invented "
    yield "claim."
    yield f"METADATA: {json.dumps(STREAMED)}"


async def _collect(eval_mock, gen_mock=None) -> list[str]:
    gen_mock = gen_mock or AsyncMock(return_value=RETRIED)
    with (
        patch("app.agents.orchestrator.run_planner", AsyncMock(return_value=MOCK_PLAN)),
        patch("app.agents.orchestrator.hybrid_search", return_value=MOCK_CHUNKS),
        patch("app.agents.orchestrator.run_generator_stream", _fake_stream),
        patch("app.agents.orchestrator.run_generator", gen_mock),
        patch("app.agents.orchestrator.run_evaluator", eval_mock),
        patch("app.agents.orchestrator._post_stream_persist", AsyncMock()),
    ):
        return [t async for t in run_streaming_pipeline("q", user_id="alice")]


def _evaluation(tokens: list[str]) -> dict:
    assert tokens[-1].startswith("EVALUATION: ")
    return json.loads(tokens[-1][len("EVALUATION: "):])


@pytest.mark.asyncio
async def test_pass_is_reported_before_stream_closes():
    eval_mock = AsyncMock(return_value=EVAL_PASS)
    tokens = await _collect(eval_mock)
    ev = _evaluation(tokens)
    assert ev["verdict"] == "PASS"
    assert ev["passed"] is True
    assert ev["replaces_stream"] is False
    assert eval_mock.await_count == 1


@pytest.mark.asyncio
async def test_fail_retries_and_replaces_streamed_answer():
    eval_mock = AsyncMock(side_effect=[EVAL_FAIL, EVAL_PASS])
    gen_mock = AsyncMock(return_value=RETRIED)
    tokens = await _collect(eval_mock, gen_mock)
    ev = _evaluation(tokens)
    assert ev["passed"] is True
    assert ev["replaces_stream"] is True
    assert ev["answer"] == RETRIED["response"]
    assert ev["attempts"] == 2
    assert "Not grounded." in gen_mock.await_args.args[0]


@pytest.mark.asyncio
async def test_retry_ceiling_is_respected():
    eval_mock = AsyncMock(return_value=EVAL_FAIL)
    tokens = await _collect(eval_mock)
    ev = _evaluation(tokens)
    assert ev["passed"] is False
    assert ev["attempts"] == MAX_RETRIES + 1
    assert eval_mock.await_count == MAX_RETRIES + 1


@pytest.mark.asyncio
async def test_evaluator_error_is_reported_as_unverified():
    eval_mock = AsyncMock(side_effect=RuntimeError("429"))
    tokens = await _collect(eval_mock)
    ev = _evaluation(tokens)
    assert ev["verdict"] == "ERROR"
    assert ev["passed"] is False
