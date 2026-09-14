import json
import re
from collections.abc import AsyncGenerator
from loguru import logger
from openai import AsyncOpenAI
from app.config import settings
from app.agents.json_utils import strip_think_blocks

GENERATOR_SYSTEM_PROMPT = """You are a Generator agent in a RAG pipeline for an AI knowledge system.

Your job is to produce a grounded, accurate response using ONLY the provided context chunks.

Rules:
1. Answer based strictly on the provided context. Do not invent facts.
2. Every claim MUST be directly supported by the retrieved chunks provided. Do not infer,
   extrapolate, or add context beyond what the chunks contain.
3. Prefer omission over unsupported synthesis. If the retrieved chunks do not
   contain sufficient information to answer a part of the query, explicitly state
   that the information is not available in the current sources rather than
   inferring or completing the gap.
4. If the chunks do not contain sufficient information to answer fully, say so
   explicitly rather than filling gaps.
5. If the context is insufficient, say exactly: "INSUFFICIENT_CONTEXT" as your
   first word, then explain what is missing.
6. Quote or closely paraphrase chunk content. Do not paraphrase so loosely that
   the source connection is lost.
7. For every key claim, add a citation like [chunk_1], [chunk_2] referring to
   the chunk index.
8. If you are uncertain about something, prefix that sentence with "UNCERTAIN:"
9. Be concise and directly address the success criteria provided.

You must respond with ONLY a JSON object in this exact format:
{
  "response": "your full answer with inline citations like [chunk_1]",
  "citations": ["chunk_1", "chunk_3"],
  "confidence": 0.85,
  "needs_retrieval": false,
  "retrieval_hint": ""
}

If context is insufficient, set needs_retrieval to true and describe what to search for in retrieval_hint.
No explanation outside the JSON. Just the JSON object."""


def _format_chunks(chunks: list[dict]) -> str:
    formatted = []
    for i, chunk in enumerate(chunks):
        source = chunk.get("source", "unknown")
        text = chunk.get("text", "")
        formatted.append(f"[chunk_{i+1}] (source: {source})\n{text}")
    return "\n\n".join(formatted)


async def run_generator(query: str, plan: dict, chunks: list[dict], model: str = "llama-3.3-70b-versatile") -> dict:
    logger.info(f"Generator running. Chunks available: {len(chunks)}")

    raw_budget = plan.get("token_budget", 800)
    token_budget = max(raw_budget, 2500) if raw_budget > 0 else 0
    if token_budget <= 0:
        return {
            "response": "INSUFFICIENT_CONTEXT: token budget is zero or negative.",
            "citations": [],
            "confidence": 0.0,
            "needs_retrieval": False,
            "retrieval_hint": "",
        }

    context_text = _format_chunks(chunks)

    user_message = f"""Query: {query}

Success Criteria: {plan.get('success_criteria', 'Provide a complete and accurate answer.')}

Context Chunks:
{context_text}

Generate a grounded response using only the context above."""

    client = AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )
    response = await client.chat.completions.create(
        model=model,
        max_tokens=token_budget,
        messages=[
            {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    content = response.choices[0].message.content
    if not content:
        logger.warning("Generator received empty/None content from model.")
        return {
            "response": "INSUFFICIENT_CONTEXT: model returned no content.",
            "citations": [],
            "confidence": 0.0,
            "needs_retrieval": True,
            "retrieval_hint": "Model returned empty response. Retry.",
        }
    raw = strip_think_blocks(content.strip())

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        result = json.loads(raw.strip())
    except (json.JSONDecodeError, ValueError) as e:
        m = re.search(r'\{[\s\S]*\}', raw)
        if m:
            try:
                result = json.loads(m.group())
            except (json.JSONDecodeError, ValueError):
                result = {}
        else:
            result = {}
        if not result:
            logger.warning(f"Generator JSON parse failed: {e}. Raw: {raw[:200]}")
            result = {
                "response": "INSUFFICIENT_CONTEXT: response could not be parsed.",
                "citations": [],
                "confidence": 0.0,
                "needs_retrieval": True,
                "retrieval_hint": "Original response was malformed. Retry with simpler query.",
            }
    logger.info(f"Generator produced response. Confidence: {result.get('confidence')}, Needs retrieval: {result.get('needs_retrieval')}")
    return result


async def run_generator_stream(
    query: str,
    plan: dict,
    chunks: list[dict],
    model: str = "llama-3.3-70b-versatile",
) -> AsyncGenerator[str, None]:
    """Stream generator tokens as they arrive, then yield a METADATA sentinel.

    Every non-empty token from the model is yielded verbatim.  After the
    stream closes, the accumulated text is parsed as JSON and a final
    "METADATA: {json}" token is yielded so the caller can extract
    citations, confidence, etc. without a second LLM call.
    """
    logger.info(f"Generator stream running. Chunks available: {len(chunks)}")

    raw_budget = plan.get("token_budget", 800)
    token_budget = max(raw_budget, 2500) if raw_budget > 0 else 0
    if token_budget <= 0:
        meta = {
            "response": "INSUFFICIENT_CONTEXT: token budget is zero or negative.",
            "citations": [],
            "confidence": 0.0,
            "needs_retrieval": False,
            "retrieval_hint": "",
        }
        yield f"METADATA: {json.dumps(meta)}"
        return

    context_text = _format_chunks(chunks)
    user_message = f"""Query: {query}

Success Criteria: {plan.get('success_criteria', 'Provide a complete and accurate answer.')}

Context Chunks:
{context_text}

Generate a grounded response using only the context above."""

    client = AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )

    accumulated: list[str] = []

    stream = await client.chat.completions.create(
        model=model,
        max_tokens=token_budget,
        messages=[
            {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        stream=True,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            accumulated.append(delta)
            yield delta

    raw = strip_think_blocks("".join(accumulated).strip())
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        result = json.loads(raw.strip())
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning(f"Generator stream JSON parse failed: {e}. Raw: {raw[:200]}")
        result = {
            "response": raw,
            "citations": [],
            "confidence": 0.0,
            "needs_retrieval": True,
            "retrieval_hint": "Stream response could not be parsed.",
        }

    meta = {
        "response": result.get("response", raw),
        "citations": result.get("citations", []),
        "confidence": result.get("confidence", 0.0),
        "needs_retrieval": result.get("needs_retrieval", False),
        "retrieval_hint": result.get("retrieval_hint", ""),
    }
    logger.info(f"Generator stream complete. confidence={meta['confidence']}")
    yield f"METADATA: {json.dumps(meta)}"