from loguru import logger
from app.agents.planner import run_planner
from app.agents.generator import run_generator
from app.agents.evaluator import run_evaluator
from app.retrieval.searcher import hybrid_search

MAX_RETRIES = 2  # Max generator retry attempts after evaluator FAIL


async def run_pipeline(query: str) -> dict:
    logger.info(f"Pipeline started for query: {query}")

    # ── Step 1: Planner ──────────────────────────────────────────
    plan = await run_planner(query)

    # ── Step 2: Hybrid Retrieval ─────────────────────────────────
    chunks = hybrid_search(
        query=plan.get("expanded_query", query),
        top_k=6,
    )
    logger.info(f"Retrieved {len(chunks)} chunks")

    # ── Step 3: Generator + Evaluator loop ───────────────────────
    generated = None
    evaluation = None
    fix_instruction = ""

    for attempt in range(1, MAX_RETRIES + 2):  # attempts: 1, 2, 3
        logger.info(f"Generator attempt {attempt}/{MAX_RETRIES + 1}")

        # If generator flagged insufficient context, re-retrieve with hint
        if generated and generated.get("needs_retrieval"):
            hint = generated.get("retrieval_hint", query)
            logger.info(f"Re-retrieving with hint: {hint}")
            extra_chunks = hybrid_search(query=hint, top_k=4)
            # Merge, deduplicate by text
            seen = {c["text"] for c in chunks}
            for c in extra_chunks:
                if c["text"] not in seen:
                    chunks.append(c)
                    seen.add(c["text"])

        # Pass evaluator critique into generator on retries
        generator_query = query
        if fix_instruction:
            generator_query = f"{query}\n\n[Previous attempt failed. Fix instruction: {fix_instruction}]"

        generated = await run_generator(generator_query, plan, chunks)

        # ── Step 4: Evaluator ────────────────────────────────────
        evaluation = await run_evaluator(query, plan, chunks, generated)

        if evaluation["verdict"] == "PASS":
            logger.info(f"Pipeline PASSED on attempt {attempt}")
            break

        fix_instruction = evaluation.get("fix_instruction", "Improve the response.")
        logger.warning(f"Evaluator FAIL on attempt {attempt}. Critique: {evaluation.get('critique')}")

        if attempt == MAX_RETRIES + 1:
            logger.warning("Max retries reached. Returning best attempt.")

    # ── Step 5: Build final response ─────────────────────────────
    return {
        "answer": generated.get("response", ""),
        "citations": generated.get("citations", []),
        "confidence": generated.get("confidence", 0),
        "plan": plan,
        "evaluation": {
            "verdict": evaluation.get("verdict"),
            "scores": evaluation.get("scores"),
            "critique": evaluation.get("critique") if evaluation.get("verdict") == "FAIL" else "",
        },
        "chunks_used": len(chunks),
    }