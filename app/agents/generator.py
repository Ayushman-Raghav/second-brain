import httpx
import json
from loguru import logger
from app.config import settings

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "meta-llama/llama-3.3-70b-instruct:free"

GENERATOR_SYSTEM_PROMPT = """You are a Generator agent in a RAG pipeline for an AI knowledge system.

Your job is to produce a grounded, accurate response using ONLY the provided context chunks.

Rules:
1. Answer based strictly on the provided context. Do not invent facts.
2. If the context is insufficient, say exactly: "INSUFFICIENT_CONTEXT" as your first word, then explain what is missing.
3. For every key claim, add a citation like [chunk_1], [chunk_2] referring to the chunk index.
4. If you are uncertain about something, prefix that sentence with "UNCERTAIN:"
5. Be concise and directly address the success criteria provided.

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


async def run_generator(query: str, plan: dict, chunks: list[dict]) -> dict:
    logger.info(f"Generator running. Chunks available: {len(chunks)}")

    context_text = _format_chunks(chunks)

    user_message = f"""Query: {query}

Success Criteria: {plan.get('success_criteria', 'Provide a complete and accurate answer.')}

Context Chunks:
{context_text}

Generate a grounded response using only the context above."""

    payload = {
        "model": MODEL,
        "max_tokens": plan.get("token_budget", 800),
        "messages": [
            {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    }

    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if response.status_code != 200:
            logger.error(f"Generator OpenRouter error {response.status_code}: {response.text}")
            raise Exception(f"OpenRouter error: {response.status_code} - {response.text}")
        data = response.json()

    raw = data["choices"][0]["message"]["content"].strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    result = json.loads(raw.strip())
    logger.info(f"Generator produced response. Confidence: {result.get('confidence')}, Needs retrieval: {result.get('needs_retrieval')}")
    return result