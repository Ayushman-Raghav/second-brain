from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ActionItem(BaseModel):
    text: str
    owner: str | None = None
    source_quote: str


class Objection(BaseModel):
    text: str
    source_quote: str


class ConversationAnalysis(BaseModel):
    conversation_id: str
    source: Literal["text", "audio"]
    transcript_chars: int
    grounded: bool
    action_items: list[ActionItem]
    objections: list[Objection]
    follow_up_draft: str
