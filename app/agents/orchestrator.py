from datetime import datetime, timezone
from loguru import logger
from app.agents.planner import run_planner
from app.agents.generator import run_generator
from app.agents.evaluator import run_evaluator
from app.retrieval.searcher import hybrid_search

MAX_RETRIES = 2


async def run_pipeline(query: str) -> dict:
    logger.info(f"Pipeline started for query: {query}")
    trace: list[dict] = []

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
    critique = ""

    for attempt in range(1, MAX_RETRIES + 2):  # attempts: 1, 2, 3
        logger.info(f"Generator attempt {attempt}/{MAX_RETRIES + 1}")

        generator_query = query
        if critique:
            generator_query = f"{query}\n\n[Previous attempt failed. Critique: {critique}]"

        generated = await run_generator(generator_query, plan, chunks)
        trace.append({
            "step": "generation",
            "attempt": attempt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tokens_used": 0,
            "result": f"confidence:{generated.get('confidence', 0)}",
            "critique": "",
        })

        evaluation = await run_evaluator(query, plan, chunks, generated)
        trace.append({
            "step": "evaluation",
            "attempt": attempt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tokens_used": 0,
            "result": evaluation["verdict"],
            "critique": evaluation.get("critique", ""),
        })

        if evaluation["verdict"] == "PASS":
            logger.info(f"Pipeline PASSED on attempt {attempt}")
            break

        critique = evaluation.get("critique", "") or evaluation.get("fix_instruction", "Improve the response.")
        logger.warning(f"Evaluator FAIL on attempt {attempt}. Critique: {critique}")

        if attempt < MAX_RETRIES + 1:
            trace.append({
                "step": "retry",
                "attempt": attempt,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "tokens_used": 0,
                "result": "retry",
                "critique": critique,
            })
        else:
            logger.warning("Max retries reached. Returning best attempt.")

    # ── Step 4: Build final response ─────────────────────────────
    passed = evaluation["verdict"] == "PASS"
    failure_flag = not passed

    cited = set(generated.get("citations", []))
    source_provenance = list(dict.fromkeys(
        chunk["source"]
        for i, chunk in enumerate(chunks)
        if f"chunk_{i + 1}" in cited
    ))

    trace.append({
        "step": "outcome",
        "attempt": attempt,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tokens_used": 0,
        "result": "passed" if passed else "exhausted",
        "critique": "" if passed else evaluation.get("critique", ""),
    })
    for event in trace:
        logger.info({"trace_event": event})

    return {
        "answer": generated.get("response", ""),
        "citations": generated.get("citations", []),
        "confidence": generated.get("confidence", 0),
        "passed": passed,
        "failure_flag": failure_flag,
        "critique": "" if passed else evaluation.get("critique", ""),
        "source_provenance": source_provenance,
        "plan": plan,
        "evaluation": {
            "verdict": evaluation.get("verdict"),
            "scores": evaluation.get("scores"),
            "critique": evaluation.get("critique") if failure_flag else "",
        },
        "chunks_used": len(chunks),
        "trace": trace,
    }
