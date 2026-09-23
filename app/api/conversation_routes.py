import asyncio

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.agents.conversation_extractor import run_extraction
from app.api.limiter import limiter
from app.connectors.conversation import ConversationConnector
from app.models.conversation import ConversationAnalysis

router = APIRouter()


class AnalyzeRequest(BaseModel):
    transcript: str | None = None
    audio_path: str | None = None
    user_id: str | None = None


@router.post("/conversations/analyze", response_model=ConversationAnalysis, tags=["Conversations"])
@limiter.limit("5/minute")
async def analyze_conversation(body: AnalyzeRequest, request: Request):
    if not body.transcript and not body.audio_path:
        raise HTTPException(
            status_code=422,
            detail="Either 'transcript' or 'audio_path' must be provided.",
        )

    connector = ConversationConnector(
        transcript=body.transcript,
        audio_path=body.audio_path,
        user_id=body.user_id,
    )

    try:
        ingested = await asyncio.to_thread(connector.ingest)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    result = await run_extraction(
        transcript=ingested["transcript"],
        conversation_id=ingested["conversation_id"],
        source_type="audio" if body.audio_path else "text",
    )
    return result
