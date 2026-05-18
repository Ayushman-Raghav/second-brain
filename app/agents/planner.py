import httpx
import json
from loguru import logger
from app.config import settings

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-chat-v3-0324:free"

PLANNER_SYSTEM_PROMPT = """You are a Planner agent in a RAG pipeline.
Your job is to analyze the user query and produce a structured retrieval plan.

You must respond with ONLY a JSON object in this exact format:
{
  "expanded_query": "improved version of the query for better retrieval",
  "search_terms": ["term1", "term2", "term3"],
  "success_criteria": "what a complete answer must address",
  "token_budget": 800,
  "complexity": "simple|medium|complex"
}

No explanation. No markdown. Just the JSON object."""


async def run_planner(query: str) -> dict:
    logger.info(f"Planner running for query: {query}")

    payload = {
        "model": MODEL,
        "max_tokens": 400,
        "messages": [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": f"Query: {query}"},
        ],
    }

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if response.status_code != 200:
            logger.error(f"OpenRouter error {response.status_code}: {response.text}")
            raise Exception(f"OpenRouter error: {response.status_code} - {response.text}")
        data = response.json()

    raw = data["choices"][0]["message"]["content"].strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    plan = json.loads(raw.strip())
    logger.info(f"Planner produced plan: {plan}")
    return plan