import pytest
from unittest.mock import AsyncMock, patch

import app.db.turbovec_store as tvs
from app.agents.orchestrator import run_pipeline
from app.retrieval.searcher import clear_bm25_corpus

MOCK_PLAN = {
    "expanded_query": "test expanded",
    "success_criteria": "Answer the question.",
    "token_budget": 500,
    "complexity": "simple",
    "permitted_scopes": [],
}
MOCK_CHUNKS = [{"text": "Fact A.", "source": "doc.pdf", "chunk_index": 0}]
MOCK_GENERATED = {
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
    "scores": {"grounding": 0.5, "source_coverage": 1, "rbac_compliance": True, "hallucination": 1.0},
    "critique": "Grounding too low.",
    "fix_instruction": "Add more citations.",
}


@pytest.fixture(autouse=True)
def reset_stores(monkeypatch, tmp_path):
    """run_pipeline() calls the real _file_answer()/write_hot_cache() on a PASS —
    neither is mocked above, so without this they write into the real indices/
    directory instead of an isolated tmp_path."""
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    monkeypatch.setattr(tvs.settings, "indices_dir", str(tmp_path))
    clear_bm25_corpus()
    yield
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    clear_bm25_corpus()


@pytest.mark.asyncio
async def test_orchestrator_pass_on_first_attempt():
    with (
        patch("app.agents.orchestrator.run_planner", AsyncMock(return_value=MOCK_PLAN)),
        patch("app.agents.orchestrator.hybrid_search", return_value=MOCK_CHUNKS),
        patch("app.agents.orchestrator.run_generator", AsyncMock(return_value=MOCK_GENERATED)),
        patch("app.agents.orchestrator.run_evaluator", AsyncMock(return_value=EVAL_PASS)),
    ):
        result = await run_pipeline("test query")

    assert result["passed"] is True
    assert result["failure_flag"] is False
    assert result["critique"] == ""
    assert result["source_provenance"] == ["doc.pdf"]
    assert result["trace"][-1]["step"] == "outcome"
    assert result["trace"][-1]["result"] == "passed"


@pytest.mark.asyncio
async def test_orchestrator_fail_then_pass_on_retry():
    gen_mock = AsyncMock(return_value=MOCK_GENERATED)
    eval_mock = AsyncMock(side_effect=[EVAL_FAIL, EVAL_PASS])

    with (
        patch("app.agents.orchestrator.run_planner", AsyncMock(return_value=MOCK_PLAN)),
        patch("app.agents.orchestrator.hybrid_search", return_value=MOCK_CHUNKS),
        patch("app.agents.orchestrator.run_generator", gen_mock),
        patch("app.agents.orchestrator.run_evaluator", eval_mock),
    ):
        result = await run_pipeline("test query")

    assert result["passed"] is True
    assert gen_mock.call_count == 2
    second_query = gen_mock.call_args_list[1].args[0]
    assert "Grounding too low" in second_query


@pytest.mark.asyncio
async def test_orchestrator_fail_after_two_retries():
    eval_mock = AsyncMock(return_value=EVAL_FAIL)

    with (
        patch("app.agents.orchestrator.run_planner", AsyncMock(return_value=MOCK_PLAN)),
        patch("app.agents.orchestrator.hybrid_search", return_value=MOCK_CHUNKS),
        patch("app.agents.orchestrator.run_generator", AsyncMock(return_value=MOCK_GENERATED)),
        patch("app.agents.orchestrator.run_evaluator", eval_mock),
    ):
        result = await run_pipeline("test query")

    assert result["passed"] is False
    assert result["failure_flag"] is True
    assert result["critique"] != ""
    assert eval_mock.call_count == 3
    assert result["trace"][-1]["result"] == "exhausted"
