import json
from functools import lru_cache
from loguru import logger
from openai import AsyncOpenAI
from app.config import settings
from app.agents.hot_cache import read_hot_cache
from app.agents.graph_context import GraphContext
from app.agents.json_utils import strip_think_blocks


@lru_cache(maxsize=1)
def _graph_context() -> GraphContext:
    return GraphContext(
        graph_path=settings.graphify_graph_path,
        report_path=settings.graphify_report_path,
    )

PLANNER_SYSTEM_PROMPT = """You are a Planner agent in a RAG pipeline.
Your job is to analyze the user query and produce a structured retrieval plan.

Complexity classification rules — choose exactly one:
- "simple": single-fact lookup, config value, named entity, ownership question,
  enumeration, yes/no — the answer exists in one or two chunks.
- "medium": requires connecting 2–3 concepts or comparing approaches across
  multiple sources. Cannot be answered from a single chunk.
- "complex": multi-hop reasoning, synthesis across many sources, architectural
  tradeoffs, system-wide analysis.

Classification examples:
  "What is the chunk size?" → simple
  "Who owns X?" → simple (ownership = single fact)
  "What connectors are currently active?" → simple
  "What is the evaluator threshold?" → simple (config value)
  "Which LLM provider do we use?" → simple
  "How does the permission system work?" → medium
  "Explain the full query pipeline" → complex
  "What decisions were made about X?" → medium
  (requires connecting multiple sources, not a single fact)
  "Why did we migrate from A to B?" → medium
  (requires comparing rationale across sources)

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

    if settings.graphify_enabled:
        query_terms = query.split()
        gc = _graph_context().get_context(query_terms)
        if gc:
            user_content = f"{gc}\n\n---\n\n{user_content}"

    client = AsyncOpenAI(
        api_key=settings.get_evaluator_api_key,
        base_url=settings.get_evaluator_base_url,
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
    raw = strip_think_blocks(content.strip())

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    plan = json.loads(raw.strip())
    logger.info(f"Planner produced plan: {plan}")
    return plan
