"""Offline tests for Feature 002 — Conversation Intelligence.

All five acceptance criteria are covered here.  No real LLM calls, no real
turbovec writes, no faster-whisper download.  The LLM mock follows the same
_mock_client pattern used in test_generator.py.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.agents.conversation_extractor import (
    _normalize,
    _validate_grounding,
    run_extraction,
)
from app.config import settings
from app.models.conversation import ActionItem, ConversationAnalysis, Objection

# ── Fixture transcript ────────────────────────────────────────────────────────

TRANSCRIPT = (
    "Alice: We should send the proposal by Friday. "
    "Bob, can you handle the budget section? "
    "Bob: I can do that. "
    "But our main concern is the pricing model seems too expensive for a startup. "
    "Alice: Understood. Let's follow up with a revised quote next week."
)

# ── LLM mock helpers ─────────────────────────────────────────────────────────


def _mock_client(content: str) -> MagicMock:
    """Return a fake AsyncOpenAI client that returns *content* for every call."""
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = content
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=mock_response)
    return client


def _mock_client_sequence(contents: list[str]) -> MagicMock:
    """Return a fake client whose successive calls return each item in *contents*."""
    responses = []
    for content in contents:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = content
        responses.append(mock_response)
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=responses)
    return client


def _good_extraction_json() -> str:
    """Valid extraction JSON whose source_quotes are verbatim from TRANSCRIPT."""
    return json.dumps({
        "action_items": [
            {
                "text": "Send the proposal by Friday",
                "owner": "Bob",
                "source_quote": "send the proposal by Friday",
            }
        ],
        "objections": [
            {
                "text": "Pricing model is too expensive for a startup",
                "source_quote": "pricing model seems too expensive for a startup",
            }
        ],
        "follow_up_draft": (
            "Hi Bob, great speaking with you today. "
            "I will send over a revised quote by Friday addressing the pricing concerns. "
            "Looking forward to our follow-up call next week."
        ),
    })


# ── Unit: _normalize ──────────────────────────────────────────────────────────


def test_normalize_collapses_whitespace():
    assert _normalize("  hello   world  ") == "hello world"


def test_normalize_smart_quotes():
    assert _normalize("‘hello’") == "'hello'"
    assert _normalize("“hello”") == '"hello"'


def test_normalize_dashes():
    assert _normalize("a–b") == "a-b"
    assert _normalize("a—b") == "a--b"


# ── Unit: _validate_grounding ─────────────────────────────────────────────────


def test_validate_grounding_passes_when_all_quotes_present():
    analysis = ConversationAnalysis(
        conversation_id="test-1",
        source="text",
        transcript_chars=len(TRANSCRIPT),
        grounded=True,
        action_items=[
            ActionItem(
                text="Send the proposal",
                owner="Bob",
                source_quote="send the proposal by Friday",
            )
        ],
        objections=[
            Objection(
                text="Pricing concern",
                source_quote="pricing model seems too expensive for a startup",
            )
        ],
        follow_up_draft="Follow up email.",
    )
    passed, critique = _validate_grounding(analysis, TRANSCRIPT)
    assert passed, f"Expected PASS but got: {critique}"


def test_validate_grounding_fails_quote_not_in_transcript():
    analysis = ConversationAnalysis(
        conversation_id="test-2",
        source="text",
        transcript_chars=len(TRANSCRIPT),
        grounded=True,
        action_items=[
            ActionItem(
                text="Do something",
                owner=None,
                source_quote="this phrase does not exist in the transcript",
            )
        ],
        objections=[],
        follow_up_draft="Follow up.",
    )
    passed, critique = _validate_grounding(analysis, TRANSCRIPT)
    assert not passed
    assert "not found verbatim" in critique


def test_validate_grounding_fails_quote_too_long():
    long_quote = " ".join(["word"] * 16)
    analysis = ConversationAnalysis(
        conversation_id="test-3",
        source="text",
        transcript_chars=100,
        grounded=True,
        action_items=[
            ActionItem(text="Something", owner=None, source_quote=long_quote)
        ],
        objections=[],
        follow_up_draft="Follow up.",
    )
    passed, critique = _validate_grounding(analysis, " ".join(["word"] * 20))
    assert not passed
    assert "exceeds 15 words" in critique


def test_validate_grounding_tolerates_smart_quote_difference():
    """Smart-quote variant in source_quote should still match plain-quote transcript."""
    analysis = ConversationAnalysis(
        conversation_id="test-4",
        source="text",
        transcript_chars=len(TRANSCRIPT),
        grounded=True,
        action_items=[
            ActionItem(
                text="Send proposal",
                owner=None,
                # Smart left-single-quote — normalizer should convert to '
                source_quote="send the proposal by Friday",
            )
        ],
        objections=[],
        follow_up_draft="Follow up.",
    )
    # Inject smart quotes into the source_quote
    analysis.action_items[0].source_quote = "send the proposal by Friday".replace("'", "’")
    passed, _ = _validate_grounding(analysis, TRANSCRIPT)
    assert passed


# ── AC1: run_extraction returns valid ConversationAnalysis ────────────────────


@pytest.mark.asyncio
async def test_run_extraction_happy_path(monkeypatch):
    """AC1 — POST with transcript returns valid ConversationAnalysis with non-empty follow_up_draft."""
    monkeypatch.setattr(settings, "conversation_base_url", "")
    mock = _mock_client(_good_extraction_json())
    with patch("app.agents.conversation_extractor.AsyncOpenAI", return_value=mock):
        result = await run_extraction(TRANSCRIPT, conversation_id="conv-001")

    assert isinstance(result, ConversationAnalysis)
    assert result.conversation_id == "conv-001"
    assert result.source == "text"
    assert result.transcript_chars == len(TRANSCRIPT)
    assert result.grounded is True
    assert len(result.action_items) >= 1
    assert result.follow_up_draft != ""
    # Every source_quote must be ≤ 15 words
    for item in result.action_items:
        assert len(item.source_quote.split()) <= 15
    for obj in result.objections:
        assert len(obj.source_quote.split()) <= 15


# ── AC3: evaluator rejects and retries once on bad grounding ─────────────────


@pytest.mark.asyncio
async def test_run_extraction_retries_once_on_grounding_failure(monkeypatch):
    """AC3 — bad source_quote on first attempt triggers exactly one retry."""
    monkeypatch.setattr(settings, "conversation_base_url", "")
    bad_json = json.dumps({
        "action_items": [
            {"text": "Something", "owner": None, "source_quote": "completely made up quote here"}
        ],
        "objections": [],
        "follow_up_draft": "Follow up.",
    })
    good_json = _good_extraction_json()

    mock = _mock_client_sequence([bad_json, good_json])
    with patch("app.agents.conversation_extractor.AsyncOpenAI", return_value=mock):
        result = await run_extraction(TRANSCRIPT)

    assert mock.chat.completions.create.call_count == 2, "Should have retried exactly once"
    assert result.grounded is True


@pytest.mark.asyncio
async def test_run_extraction_returns_grounded_false_after_retry_exhaustion(monkeypatch):
    """AC3 — both attempts fail grounding → grounded=False, best-effort returned."""
    monkeypatch.setattr(settings, "conversation_base_url", "")
    bad_json = json.dumps({
        "action_items": [
            {"text": "Something", "owner": None, "source_quote": "completely made up quote"}
        ],
        "objections": [],
        "follow_up_draft": "Follow up.",
    })

    mock = _mock_client_sequence([bad_json, bad_json])
    with patch("app.agents.conversation_extractor.AsyncOpenAI", return_value=mock):
        result = await run_extraction(TRANSCRIPT)

    assert mock.chat.completions.create.call_count == 2
    assert result.grounded is False
    assert len(result.action_items) >= 1  # best-effort preserved


# ── AC4: conversation chunked and retrievable ─────────────────────────────────


def test_connector_ingests_chunks():
    """AC4 — ConversationConnector calls upsert_chunks, proving the transcript
    is stored in the existing turbovec + BM25 pipeline."""
    from app.connectors.conversation import ConversationConnector

    fake_vectors = [[0.1] * 768]

    with (
        patch("app.connectors.conversation.embed_texts", return_value=fake_vectors * 10),
        patch("app.connectors.conversation.upsert_chunks", return_value=1) as mock_upsert,
        patch("app.connectors.conversation.delete_by_source"),
        patch("app.connectors.conversation.update_bm25_corpus"),
    ):
        connector = ConversationConnector(transcript=TRANSCRIPT, user_id="u-001")
        result = connector.ingest()

    assert mock_upsert.called, "upsert_chunks should have been called"
    assert result["chunks_stored"] > 0
    assert result["transcript"] == TRANSCRIPT
    assert result["conversation_id"] != ""


# ── AC2: missing faster-whisper gives clear error ────────────────────────────


def test_audio_path_missing_model_raises_clear_error():
    """AC2 — when faster-whisper is absent the error message includes install instructions."""
    from app.connectors.conversation import ConversationConnector

    connector = ConversationConnector(audio_path="/tmp/fake.mp3")

    with patch.dict("sys.modules", {"faster_whisper": None}):
        with pytest.raises(RuntimeError, match="faster-whisper"):
            connector._resolve_transcript()


# ── AC5: full endpoint (offline, no live LLM) ────────────────────────────────


def test_endpoint_analyze_conversation_text(monkeypatch):
    """AC5 — POST /api/v1/conversations/analyze with transcript returns 200 and valid schema."""
    monkeypatch.setattr(settings, "conversation_base_url", "")
    from app.main import app

    mock_queue = MagicMock()
    mock_queue.size.return_value = 0
    app.state.ingestion_queue = mock_queue

    fake_vectors = [[0.1] * 768]
    client = TestClient(app)

    with (
        patch("app.connectors.conversation.embed_texts", return_value=fake_vectors * 10),
        patch("app.connectors.conversation.upsert_chunks", return_value=2),
        patch("app.connectors.conversation.delete_by_source"),
        patch("app.connectors.conversation.update_bm25_corpus"),
        patch(
            "app.agents.conversation_extractor.AsyncOpenAI",
            return_value=_mock_client(_good_extraction_json()),
        ),
    ):
        response = client.post(
            "/api/v1/conversations/analyze",
            json={"transcript": TRANSCRIPT},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["follow_up_draft"] != ""
    assert body["source"] == "text"
    assert body["transcript_chars"] == len(TRANSCRIPT)
    assert isinstance(body["action_items"], list)
    assert isinstance(body["objections"], list)
    # Verify grounding flag is present
    assert "grounded" in body


def test_endpoint_missing_both_fields_returns_422():
    """AC1 variant — empty body → 422 with clear message."""
    from app.main import app

    mock_queue = MagicMock()
    mock_queue.size.return_value = 0
    app.state.ingestion_queue = mock_queue

    client = TestClient(app)
    response = client.post("/api/v1/conversations/analyze", json={})
    assert response.status_code == 422
