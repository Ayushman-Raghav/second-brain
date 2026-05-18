import json
from loguru import logger
from openai import AsyncOpenAI
from app.config import settings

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

    client = AsyncOpenAI(
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
    )
    response = await client.chat.completions.create(
        model=settings.planner_model,
        max_tokens=400,
        messages=[
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": f"Query: {query}"},
        ],
    )

    raw = response.choices[0].message.content.strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    plan = json.loads(raw.strip())
    logger.info(f"Planner produced plan: {plan}")
    return plan
