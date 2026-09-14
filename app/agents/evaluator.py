import json
import re
from loguru import logger
from openai import AsyncOpenAI
from app.config import settings
from app.agents.json_utils import strip_think_blocks

EVALUATOR_SYSTEM_PROMPT = """You are an Evaluator agent in a RAG pipeline. Critically assess the generated response.

Score these 3 dimensions:

1. grounding (float 0.0-1.0): fraction of claims directly traceable to text in the provided chunks.
   1.0 = every claim grounded. 0.0 = nothing grounded.

2. source_coverage (int): count of distinct source documents that are actually cited in the response.

3. hallucination (float 0.0-1.0): degree of invented facts not present in any chunk.
   1.0 = zero hallucination (fully safe). 0.0 = heavily hallucinated.

Respond with ONLY this JSON object:
{
  "grounding": 0.0,
  "source_coverage": 0,
  "hallucination": 0.0,
  "critique": "Specific explanation of failures. Empty string if all dimensions are strong.",
  "fix_instruction": "Exact instruction to the Generator on how to improve. Empty string if all strong."
}

Be strict. If in doubt, score conservatively. No explanation outside the JSON."""


async def run_evaluator(
    query: str,
    plan: dict,
    chunks: list[dict],
    generated: dict,
    model: str = "llama-3.1-70b-versatile",
) -> dict:
    logger.info("Evaluator running...")

    chunks_summary = "\n".join(
        f"[chunk_{i + 1}] (source: {c.get('source', 'unknown')}): {c.get('text', '')[:200]}..."
        for i, c in enumerate(chunks)
    )

    user_message = f"""Original Query: {query}

Success Criteria: {plan.get('success_criteria', '')}

Available Context Chunks:
{chunks_summary}

Generated Response to evaluate:
{generated.get('response', '')}

Cited chunks: {generated.get('citations', [])}
Confidence claimed: {generated.get('confidence', 0)}

Evaluate grounding, source_coverage, and hallucination strictly."""

    effective_model = settings.evaluator_model_override if settings.evaluator_model_override else model
    client = AsyncOpenAI(
        api_key=settings.get_evaluator_api_key,
        base_url=settings.get_evaluator_base_url,
    )
    response = await client.chat.completions.create(
        model=effective_model,
        max_tokens=2500,
        messages=[
            {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    content = response.choices[0].message.content
    if not content:
        logger.warning("Evaluator received empty/None content from model — using conservative defaults.")
        llm_scores = {"grounding": 0.0, "source_coverage": 0, "hallucination": 0.0,
                      "critique": "Evaluator model returned no content.", "fix_instruction": "Retry."}
    else:
        raw = strip_think_blocks(content.strip())
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        try:
            llm_scores = json.loads(raw.strip())
        except (json.JSONDecodeError, ValueError):
            m = re.search(r'\{[\s\S]*\}', raw)
            if m:
                try:
                    llm_scores = json.loads(m.group())
                except (json.JSONDecodeError, ValueError):
                    llm_scores = {}
            else:
                llm_scores = {}
            if not llm_scores:
                logger.warning(f"Evaluator JSON parse failed entirely. Raw: {raw[:300]}")
                llm_scores = {"grounding": 0.0, "source_coverage": 0, "hallucination": 0.0,
                              "critique": "Evaluator response was unparseable.", "fix_instruction": ""}

    # RBAC compliance computed in code — not delegated to the LLM
    permitted_scopes = plan.get("permitted_scopes", [])
    citations = generated.get("citations", [])
    cited_sources: set[str] = set()
    for c in citations:
        if c.startswith("chunk_") and c[6:].isdigit():
            idx = int(c[6:]) - 1
            if 0 <= idx < len(chunks):
                cited_sources.add(chunks[idx].get("source", ""))
    rbac_compliance = (not permitted_scopes) or all(src in permitted_scopes for src in cited_sources)

    grounding = float(llm_scores.get("grounding", 0.0))
    source_coverage = int(llm_scores.get("source_coverage", 0))
    hallucination = float(llm_scores.get("hallucination", 0.0))
    critique = llm_scores.get("critique", "")
    fix_instruction = llm_scores.get("fix_instruction", "")

    # Hard threshold gates (code-authoritative, not LLM-authoritative)
    failures: list[str] = []
    if grounding < settings.eval_grounding_threshold:
        failures.append(f"grounding {grounding:.2f} < {settings.eval_grounding_threshold}")
    if source_coverage < settings.eval_source_coverage_min:
        failures.append(f"source_coverage {source_coverage} < {settings.eval_source_coverage_min}")
    if not rbac_compliance:
        out_of_scope = cited_sources - set(permitted_scopes)
        failures.append(f"RBAC violation: {out_of_scope} not in permitted_scopes")
    if hallucination < settings.eval_hallucination_threshold:
        failures.append(f"hallucination {hallucination:.2f} < {settings.eval_hallucination_threshold}")

    verdict = "PASS" if not failures else "FAIL"
    if failures:
        if not critique:
            critique = "Failed: " + "; ".join(failures)
        if not fix_instruction:
            fix_instruction = "Address these issues: " + "; ".join(failures)

    result = {
        "verdict": verdict,
        "scores": {
            "grounding": grounding,
            "source_coverage": source_coverage,
            "rbac_compliance": rbac_compliance,
            "hallucination": hallucination,
        },
        "critique": critique if verdict == "FAIL" else "",
        "fix_instruction": fix_instruction if verdict == "FAIL" else "",
    }
    logger.info(f"Evaluator verdict: {verdict} | Scores: {result['scores']} | Failures: {failures}")
    return result
