import json
from loguru import logger
from openai import AsyncOpenAI
from app.config import settings
from app.agents.hot_cache import read_hot_cache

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


async def run_planner(query: str, user_id: str | None = None) -> dict:
    logger.info(f"Planner running for query: {query} user_id={user_id!r}")

    hot = read_hot_cache()
    user_content = (
        f"Previous session context:\n{hot}\n\n---\n\nQuery: {query}"
        if hot
        else f"Query: {query}"
    )

    client = AsyncOpenAI(
        api_key=settings.groq_api_key,
        base_url="https://api.groq.com/openai/v1",
    )
    response = await client.chat.completions.create(
        model=settings.planner_model,
        max_tokens=400,
        messages=[
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    )

    logger.debug(f"Planner raw response: {response}")

    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError(f"Planner received empty content from model. Full response: {response}")
    raw = content.strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    plan = json.loads(raw.strip())
    logger.info(f"Planner produced plan: {plan}")
    return plan
