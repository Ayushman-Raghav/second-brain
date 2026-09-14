import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents.generator import run_generator

PLAN = {
    "expanded_query": "test query",
    "success_criteria": "Answer the question.",
    "token_budget": 500,
    "complexity": "simple",
}
CHUNKS = [
    {"text": "Fact A is true.", "source": "doc_a.pdf", "chunk_index": 0},
    {"text": "Fact B is also true.", "source": "doc_b.pdf", "chunk_index": 0},
]


def _mock_client(content: str) -> MagicMock:
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = content
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=mock_response)
    return client


@pytest.mark.asyncio
async def test_generator_happy_path():
    reply = json.dumps({
        "response": "Fact A [chunk_1]. Fact B [chunk_2].",
        "citations": ["chunk_1", "chunk_2"],
        "confidence": 0.9,
        "needs_retrieval": False,
        "retrieval_hint": "",
    })
    with patch("app.agents.generator.AsyncOpenAI", return_value=_mock_client(reply)):
        result = await run_generator("test query", PLAN, CHUNKS)

    assert result["citations"] == ["chunk_1", "chunk_2"]
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["needs_retrieval"] is False


@pytest.mark.asyncio
async def test_generator_insufficient_context():
    reply = json.dumps({
        "response": "INSUFFICIENT_CONTEXT: No relevant chunks found.",
        "citations": [],
        "confidence": 0.1,
        "needs_retrieval": True,
        "retrieval_hint": "search for topic X",
    })
    with patch("app.agents.generator.AsyncOpenAI", return_value=_mock_client(reply)):
        result = await run_generator("test query", PLAN, [])

    assert result["needs_retrieval"] is True
    assert result["retrieval_hint"] != ""
    assert result["response"].startswith("INSUFFICIENT_CONTEXT")


@pytest.mark.asyncio
async def test_generator_respects_token_budget():
    reply = json.dumps({
        "response": "Short answer [chunk_1].",
        "citations": ["chunk_1"],
        "confidence": 0.8,
        "needs_retrieval": False,
        "retrieval_hint": "",
    })
    plan_250 = {**PLAN, "token_budget": 250}
    mock_client = _mock_client(reply)
    with patch("app.agents.generator.AsyncOpenAI", return_value=mock_client):
        await run_generator("test query", plan_250, CHUNKS)

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["max_tokens"] == 2500


@pytest.mark.asyncio
async def test_generator_zero_budget_skips_api():
    plan_zero = {**PLAN, "token_budget": 0}
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock()
    with patch("app.agents.generator.AsyncOpenAI", return_value=mock_client):
        result = await run_generator("test query", plan_zero, CHUNKS)

    mock_client.chat.completions.create.assert_not_called()
    assert "INSUFFICIENT_CONTEXT" in result["response"]
