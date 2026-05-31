"""Conversation Intelligence extraction agent.

Produces a ConversationAnalysis (action items, objections, follow-up draft)
from a raw transcript.  Uses the same AsyncOpenAI client pattern as generator.py
— engine is controlled by settings.llm_base_url / settings.llm_api_key so that
switching between Ollama (default) and OpenRouter is a .env change, not a
code change.  Model is settings.conversation_model (default: "qwen3:8b").
"""

from __future__ import annotations

import json
import re
import uuid

from loguru import logger
from openai import AsyncOpenAI

from app.config import settings
from app.models.conversation import ActionItem, ConversationAnalysis, Objection

# Map smart-quote / en-dash / em-dash characters to ASCII equivalents so that
# whitespace-collapsed comparisons don't fail on encoding differences alone.
_QUOTE_TABLE = str.maketrans({
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "--",
})

_EXTRACTION_SYSTEM_PROMPT = """\
You are a conversation analysis agent. Extract structured intelligence from a
sales call or meeting transcript.

Return ONLY a valid JSON object — no markdown fences, no explanation — with
this exact schema:
{
  "action_items": [
    {"text": "...", "owner": "person or null", "source_quote": "verbatim ≤15-word quote"}
  ],
  "objections": [
    {"text": "...", "source_quote": "verbatim ≤15-word quote"}
  ],
  "follow_up_draft": "2-3 sentence follow-up email draft"
}

Rules:
1. source_quote MUST be copied verbatim from the transcript — exact words, exact order.
2. source_quote MUST be 15 words or fewer.
3. Return empty lists when nothing is present.
4. follow_up_draft must be non-empty.
5. Return ONLY the JSON object.
6. For action_items, anchor source_quote to the speaker who COMMITTED to the action
   (their promise or confirmation), not the person who requested it. Set owner to
   that committing speaker. If no explicit commitment exists, fall back to quoting
   the request and set owner to the party expected to act.

--- Example ---
Transcript:
  Alex: Can you get me the updated numbers by end of week?
  Sam: Sure, I'll have those to you by Friday.

Correct output for the action item:
  {"text": "Send updated numbers by Friday", "owner": "Sam", "source_quote": "I'll have those to you by Friday"}

Wrong output (do NOT do this — quotes the requester, not the commitment):
  {"text": "Send updated numbers by Friday", "owner": "Sam", "source_quote": "Can you get me the updated numbers"}
--- End example ---"""


def _normalize(text: str) -> str:
    """Collapse whitespace and convert smart quotes/dashes to ASCII."""
    return re.sub(r"\s+", " ", text.translate(_QUOTE_TABLE)).strip()


def _validate_grounding(result: ConversationAnalysis, transcript: str) -> tuple[bool, str]:
    """Return (passed, critique).  Checks every source_quote is:
    - ≤15 words
    - present verbatim (after normalization) in the transcript
    """
    norm_transcript = _normalize(transcript)
    issues: list[str] = []

    for item in result.action_items:
        quote = item.source_quote
        if len(quote.split()) > 15:
            issues.append(
                f"action_item source_quote exceeds 15 words ({len(quote.split())}): {quote!r}"
            )
        elif _normalize(quote) not in norm_transcript:
            issues.append(
                f"action_item source_quote not found verbatim in transcript: {quote!r}"
            )

    for obj in result.objections:
        quote = obj.source_quote
        if len(quote.split()) > 15:
            issues.append(
                f"objection source_quote exceeds 15 words ({len(quote.split())}): {quote!r}"
            )
        elif _normalize(quote) not in norm_transcript:
            issues.append(
                f"objection source_quote not found verbatim in transcript: {quote!r}"
            )

    return (not issues, "\n".join(issues))


def _parse_llm_response(raw: str) -> dict:
    raw = raw.strip()
    # Strip optional markdown fence
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw.strip())
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
    return {}


async def run_extraction(
    transcript: str,
    conversation_id: str | None = None,
    source_type: str = "text",
) -> ConversationAnalysis:
    """Extract ConversationAnalysis from a transcript.

    Attempts extraction once; if grounding validation fails, retries once with
    the critique injected.  On second failure, returns best-effort result with
    grounded=False.
    """
    cid = conversation_id or str(uuid.uuid4())
    base_url = settings.conversation_base_url or settings.llm_base_url
    model = settings.conversation_model
    _anthropic_mode = base_url.lower() == "anthropic"

    if _anthropic_mode:
        import anthropic as _anthropic_sdk
        api_key = settings.conversation_api_key or settings.anthropic_api_key
        _client: object = _anthropic_sdk.AsyncAnthropic(api_key=api_key)
    else:
        api_key = settings.conversation_api_key or settings.groq_api_key or settings.llm_api_key
        _client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    user_message = f"Transcript:\n\n{transcript}"
    best_effort: ConversationAnalysis | None = None
    critique = ""

    for attempt in range(2):  # initial + 1 retry (spec: "one retry on failure")
        if attempt > 0 and critique:
            user_message = (
                f"Transcript:\n\n{transcript}\n\n"
                f"Your previous extraction had these grounding issues:\n{critique}\n\n"
                "Fix every source_quote so it is copied verbatim (≤15 words) from "
                "the transcript above."
            )

        logger.info(f"Extraction attempt {attempt + 1}/2 for conversation {cid}")

        if _anthropic_mode:
            response = await _client.messages.create(  # type: ignore[union-attr]
                model=model,
                max_tokens=1000,
                system=_EXTRACTION_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}],
            )
            content = response.content[0].text if response.content else ""
        else:
            response = await _client.chat.completions.create(  # type: ignore[union-attr]
                model=model,
                max_tokens=1000,
                messages=[
                    {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
            )
            content = response.choices[0].message.content or ""
        data = _parse_llm_response(content)

        if not data:
            critique = "LLM response could not be parsed as JSON."
            logger.warning(f"Extraction attempt {attempt + 1}: JSON parse failure. Raw: {content[:200]}")
            continue

        try:
            candidate = ConversationAnalysis(
                conversation_id=cid,
                source=source_type,  # type: ignore[arg-type]
                transcript_chars=len(transcript),
                grounded=True,
                action_items=[ActionItem(**ai) for ai in data.get("action_items", [])],
                objections=[Objection(**obj) for obj in data.get("objections", [])],
                follow_up_draft=data.get("follow_up_draft", ""),
            )
        except Exception as exc:
            critique = f"Response did not match expected schema: {exc}"
            logger.warning(f"Extraction attempt {attempt + 1}: schema error: {exc}")
            continue

        passed, critique = _validate_grounding(candidate, transcript)
        if passed:
            logger.info(f"Extraction grounding check passed on attempt {attempt + 1}")
            return candidate

        logger.warning(f"Extraction attempt {attempt + 1} grounding FAIL:\n{critique}")
        best_effort = candidate

    # Retry exhausted — surface best-effort with grounded=False
    logger.warning(f"Extraction grounding failed after 2 attempts for {cid}; returning grounded=False")
    if best_effort is not None:
        return best_effort.model_copy(update={"grounded": False})

    return ConversationAnalysis(
        conversation_id=cid,
        source=source_type,  # type: ignore[arg-type]
        transcript_chars=len(transcript),
        grounded=False,
        action_items=[],
        objections=[],
        follow_up_draft="Unable to extract conversation intelligence from this transcript.",
    )
