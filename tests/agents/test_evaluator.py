import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents.evaluator import run_evaluator
import app.agents.evaluator as ev

PLAN = {"success_criteria": "Answer completely.", "permitted_scopes": []}
CHUNKS = [
    {"text": "Policy is 90 days.", "source": "policy.pdf", "chunk_index": 0},
    {"text": "Exceptions apply.", "source": "legal.pdf", "chunk_index": 0},
]
GENERATED = {
    "response": "Policy is 90 days [chunk_1]. Exceptions apply [chunk_2].",
    "citations": ["chunk_1", "chunk_2"],
    "confidence": 0.9,
}


def _mock_client(scores: dict) -> MagicMock:
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = json.dumps(scores)
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=mock_response)
    return client


@pytest.mark.asyncio
async def test_evaluator_pass():
    scores = {
        "grounding": 0.95, "source_coverage": 2, "hallucination": 1.0,
        "critique": "", "fix_instruction": "",
    }
    with patch("app.agents.evaluator.AsyncOpenAI", return_value=_mock_client(scores)):
        result = await run_evaluator("query", PLAN, CHUNKS, GENERATED)

    assert result["verdict"] == "PASS"
    assert result["critique"] == ""
    assert result["scores"]["rbac_compliance"] is True


@pytest.mark.asyncio
async def test_evaluator_grounding_fail():
    scores = {
        "grounding": 0.5, "source_coverage": 2, "hallucination": 1.0,
        "critique": "Low grounding.", "fix_instruction": "Add citations.",
    }
    with patch("app.agents.evaluator.AsyncOpenAI", return_value=_mock_client(scores)):
        result = await run_evaluator("query", PLAN, CHUNKS, GENERATED)

    assert result["verdict"] == "FAIL"
    assert result["scores"]["grounding"] == 0.5


@pytest.mark.asyncio
async def test_evaluator_source_coverage_fail():
    scores = {
        "grounding": 0.9, "source_coverage": 0, "hallucination": 1.0,
        "critique": "No sources cited.", "fix_instruction": "Cite a source.",
    }
    generated_no_cit = {**GENERATED, "citations": []}
    with patch("app.agents.evaluator.AsyncOpenAI", return_value=_mock_client(scores)):
        result = await run_evaluator("query", PLAN, CHUNKS, generated_no_cit)

    assert result["verdict"] == "FAIL"
    assert result["scores"]["source_coverage"] == 0


@pytest.mark.asyncio
async def test_evaluator_rbac_fail():
    # chunk_2 is from legal.pdf which is not in permitted_scopes
    plan_rbac = {**PLAN, "permitted_scopes": ["policy.pdf"]}
    scores = {
        "grounding": 0.95, "source_coverage": 2, "hallucination": 1.0,
        "critique": "", "fix_instruction": "",
    }
    with patch("app.agents.evaluator.AsyncOpenAI", return_value=_mock_client(scores)):
        result = await run_evaluator("query", plan_rbac, CHUNKS, GENERATED)

    assert result["verdict"] == "FAIL"
    assert result["scores"]["rbac_compliance"] is False


@pytest.mark.asyncio
async def test_evaluator_hallucination_fail(monkeypatch):
    monkeypatch.setattr(ev.settings, "eval_hallucination_threshold", 1.0)
    scores = {
        "grounding": 0.9, "source_coverage": 2, "hallucination": 0.6,
        "critique": "Hallucinated facts.", "fix_instruction": "Remove unsupported claims.",
    }
    with patch("app.agents.evaluator.AsyncOpenAI", return_value=_mock_client(scores)):
        result = await run_evaluator("query", PLAN, CHUNKS, GENERATED)

    assert result["verdict"] == "FAIL"
    assert result["scores"]["hallucination"] == 0.6
