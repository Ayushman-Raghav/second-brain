import httpx
import json
from loguru import logger
from app.config import settings

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "meta-llama/llama-3.3-70b-instruct:free"

EVALUATOR_SYSTEM_PROMPT = """You are an Evaluator agent in a RAG pipeline. Your job is to critically assess a generated response.

Evaluate the response on these 4 criteria. Each is scored 0.0 to 1.0:

1. grounding       - Is every claim traceable to a provided chunk? (0 = hallucinated, 1 = fully grounded)
2. completeness    - Does the response satisfy the success criteria? (0 = missing key info, 1 = fully addressed)
3. hallucination   - Are there any invented facts not in context? (0 = heavily hallucinated, 1 = no hallucination)
4. consistency     - Is the response internally consistent and coherent? (0 = contradictory, 1 = fully consistent)

Hard thresholds for PASS:
- grounding >= 0.7
- completeness >= 0.6
- hallucination >= 0.8
- consistency >= 0.7

You must respond with ONLY a JSON object in this exact format:
{
  "verdict": "PASS" or "FAIL",
  "scores": {
    "grounding": 0.0,
    "completeness": 0.0,
    "hallucination": 0.0,
    "consistency": 0.0
  },
  "critique": "Specific explanation of what failed and what needs to be fixed. Empty string if PASS.",
  "fix_instruction": "Exact instruction to the Generator on how to improve. Empty string if PASS."
}

Be strict. If in doubt, FAIL. No explanation outside the JSON."""


async def run_evaluator(
    query: str,
    plan: dict,
    chunks: list[dict],
    generated: dict,
) -> dict:
    logger.info("Evaluator running...")

    chunks_summary = "\n".join(
        [f"[chunk_{i+1}]: {c.get('text', '')[:200]}..." for i, c in enumerate(chunks)]
    )

    user_message = f"""Original Query: {query}

Success Criteria: {plan.get('success_criteria', '')}

Available Context Chunks (summaries):
{chunks_summary}

Generated Response to evaluate:
{generated.get('response', '')}

Cited chunks: {generated.get('citations', [])}
Confidence claimed: {generated.get('confidence', 0)}

Evaluate this response strictly against the 4 criteria."""

    payload = {
        "model": MODEL,
        "max_tokens": 600,
        "messages": [
            {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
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
            logger.error(f"Evaluator OpenRouter error {response.status_code}: {response.text}")
            raise Exception(f"OpenRouter error: {response.status_code} - {response.text}")
        data = response.json()

    raw = data["choices"][0]["message"]["content"].strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    result = json.loads(raw.strip())
    logger.info(f"Evaluator verdict: {result.get('verdict')} | Scores: {result.get('scores')}")
    return result