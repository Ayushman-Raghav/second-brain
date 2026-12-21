import asyncio
import hashlib
import json
import time
from collections.abc import AsyncGenerator
from datetime import datetime, timezone
from loguru import logger
from app.agents.planner import run_planner
from app.agents.generator import run_generator, run_generator_stream
from app.agents.evaluator import run_evaluator
from app.agents import model_router
from app.agents.hot_cache import write_hot_cache
from app.memory.guardrails import CompositeConfidence
from app.retrieval.searcher import hybrid_search, update_bm25_corpus
from app.db.turbovec_store import upsert_chunks
from app.db import trace_store
from app.ingestion.embedder import embed_texts
from app.ingestion.file_connector import stable_chunk_id
from app.evaluation.benchmark_runner import run_benchmarks
from app.config import settings

MAX_RETRIES = 2


def _file_answer(query: str, answer: str, source_provenance: list[str]) -> None:
    if settings.demo_mode:
        return
    qhash = hashlib.sha256(query.encode()).hexdigest()[:16]
    source = f"answer::{qhash}"
    text = f"Q: {query}\nA: {answer}"
    chunk_id = stable_chunk_id(source, 0)
    vectors = embed_texts([text])
    chunk = {
        "id": chunk_id,
        "vector": vectors[0],
        "text": text,
        "source": source,
        "chunk_index": 0,
        "file_type": "answer",
        "source_type": "answer",
    }
    upsert_chunks([chunk])
    update_bm25_corpus([{
        "text": text,
        "source": source,
        "chunk_index": 0,
        "source_type": "answer",
    }])
    logger.info(f"Filed answer ingested: {source}")


async def run_pipeline(query: str, user_id: str | None = None, benchmark_mode: bool = False) -> dict:
    logger.info(f"Pipeline started for query: {query} user_id={user_id!r}")
    _start = time.monotonic()
    trace: list[dict] = []

    from app.auth.permissions import get_allowed_chunk_ids
    allowlist = get_allowed_chunk_ids(user_id)

    # ── Step 1: Planner ──────────────────────────────────────────
    plan = await run_planner(query, user_id=user_id)

    # ── Step 1b: Model Routing ────────────────────────────────────
    gen_model, eval_model = model_router.route(plan.get("complexity"))
    logger.info(
        f"Model routing: complexity={plan.get('complexity')} | "
        f"generator={gen_model} | evaluator={eval_model}"
    )
    trace.append({
        "step": "model_routing",
        "attempt": 0,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tokens_used": 0,
        "result": (
            f"complexity:{plan.get('complexity')} "
            f"generator:{gen_model} "
            f"evaluator:{eval_model}"
        ),
        "critique": "",
    })

    # ── Step 2: Hybrid Retrieval ─────────────────────────────────
    chunks = hybrid_search(
        query=plan.get("expanded_query", query),
        top_k=6,
        allowlist=allowlist,
    )
    logger.info(f"Retrieved {len(chunks)} chunks")

    # ── Step 3: Generator + Evaluator loop ───────────────────────
    generated = None
    evaluation = None
    critique = ""

    if benchmark_mode:
        generated = await run_generator(query, plan, chunks, model=gen_model)
        cited = set(generated.get("citations", []))
        return {
            "answer": generated.get("response", ""),
            "citations": generated.get("citations", []),
            "confidence": generated.get("confidence", 0),
            "passed": None,        # None = evaluator did not run (not FAIL)
            "failure_flag": None,
            "critique": "",
            "source_provenance": list(dict.fromkeys(
                c["source"] for i, c in enumerate(chunks)
                if f"chunk_{i + 1}" in cited
            )),
            "plan": plan,
            "evaluation": None,    # None = not run (not FAIL verdict)
            "chunks_used": len(chunks),
            "trace": trace,
        }

    for attempt in range(1, MAX_RETRIES + 2):  # attempts: 1, 2, 3
        logger.info(f"Generator attempt {attempt}/{MAX_RETRIES + 1}")

        generator_query = query
        if critique:
            generator_query = f"{query}\n\n[Previous attempt failed. Critique: {critique}]"

        generated = await run_generator(generator_query, plan, chunks, model=gen_model)
        trace.append({
            "step": "generation",
            "attempt": attempt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tokens_used": 0,
            "result": f"confidence:{generated.get('confidence', 0)}",
            "critique": "",
        })

        evaluation = await run_evaluator(query, plan, chunks, generated, model=eval_model)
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

    grounding = evaluation.get("scores", {}).get("grounding", 0.0)

    # ── Step 4b: Guardrails ───────────────────────────────────────
    guardrails_ts = datetime.now(timezone.utc).isoformat()
    citations = generated.get("citations", [])
    composite_score = CompositeConfidence(
        retrieval_score=min(len(chunks) / 6, 1.0) if chunks else 0.0,
        citation_density=min(len(citations) / max(len(chunks), 1), 1.0),
        evaluator_score=grounding,
        freshness_score=1.0,
        source_agreement=(
            min(evaluation.get("scores", {}).get("source_coverage", 0) / len(chunks), 1.0)
            if chunks else 0.0
        ),
    ).composite()
    gate_pass = passed and composite_score >= 0.75
    logger.info(
        f"Guardrails: composite={composite_score} gate={'pass' if gate_pass else 'reject'} "
        f"source_type=generated"
    )
    trace.append({
        "step": "guardrails",
        "attempt": attempt,
        "timestamp": guardrails_ts,
        "tokens_used": 0,
        "result": f"gate:{'pass' if gate_pass else 'reject'} composite:{composite_score}",
        "critique": "source_type:generated",
    })

    # ── Step 4c: Benchmarks ───────────────────────────────────────
    latency_ms = (time.monotonic() - _start) * 1000
    bm = run_benchmarks(
        query=query,
        response=generated,
        retrieved_chunks=chunks,
        latency_ms=latency_ms,
        complexity=plan.get("complexity", "medium"),
    )
    trace.append({
        "step": "benchmark",
        "attempt": attempt,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tokens_used": 0,
        "result": (
            f"faithfulness:{bm.faithfulness} "
            f"hallucination:{bm.hallucination_rate} citation:{bm.citation_correctness}"
        ),
        "critique": f"latency:{latency_ms:.0f}ms complexity:{bm.complexity_tier}",
    })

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

    result = {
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

    # ── Step 5: Persistence ──────────────────────────────────────
    write_hot_cache(query, result, user_id=user_id)

    if gate_pass and grounding >= settings.eval_grounding_threshold:
        _file_answer(query, result["answer"], source_provenance)

    # ── Step 6: Observability ────────────────────────────────────
    trace_store.log_trace(query, result)

    return result


# ── Streaming pipeline ────────────────────────────────────────────────────────

async def _post_stream_persist(
    query: str,
    plan: dict,
    chunks: list[dict],
    generated: dict,
    evaluation: dict,
    start_time: float,
    user_id: str | None,
) -> None:
    """Guardrails, benchmarks, and persistence for an already-evaluated stream."""
    try:
        passed = evaluation["verdict"] == "PASS"
        failure_flag = not passed

        cited = set(generated.get("citations", []))
        source_provenance = list(dict.fromkeys(
            chunk["source"]
            for i, chunk in enumerate(chunks)
            if f"chunk_{i + 1}" in cited
        ))

        grounding = evaluation.get("scores", {}).get("grounding", 0.0)

        citations = generated.get("citations", [])
        composite_score = CompositeConfidence(
            retrieval_score=min(len(chunks) / 6, 1.0) if chunks else 0.0,
            citation_density=min(len(citations) / max(len(chunks), 1), 1.0),
            evaluator_score=grounding,
            freshness_score=1.0,
            source_agreement=(
                min(evaluation.get("scores", {}).get("source_coverage", 0) / len(chunks), 1.0)
                if chunks else 0.0
            ),
        ).composite()
        gate_pass = passed and composite_score >= 0.75

        latency_ms = (time.monotonic() - start_time) * 1000
        run_benchmarks(
            query=query,
            response=generated,
            retrieved_chunks=chunks,
            latency_ms=latency_ms,
            complexity=plan.get("complexity", "medium"),
        )

        result = {
            "answer": generated.get("response", ""),
            "citations": citations,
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
        }

        write_hot_cache(query, result, user_id=user_id)

        if gate_pass and grounding >= settings.eval_grounding_threshold:
            _file_answer(query, result["answer"], source_provenance)

        trace_store.log_trace(query, result)
        logger.info(
            f"Post-stream persistence complete. passed={passed} "
            f"composite={composite_score}"
        )
    except Exception as exc:
        logger.error(f"Post-stream persistence failed: {exc}")


async def run_streaming_pipeline(
    query: str,
    user_id: str | None = None,
) -> AsyncGenerator[str, None]:
    """Streaming variant of run_pipeline.

    Yields raw generator tokens as they arrive, then a METADATA sentinel,
    then an EVALUATION sentinel. The stream does not close until the
    Evaluator has judged the answer:

    * PASS on the streamed answer → ``EVALUATION: {"verdict": "PASS",
      "replaces_stream": false, ...}``.
    * FAIL → the same Generator ↔ Evaluator retry loop as run_pipeline runs
      (non-streamed, same 3-attempt ceiling). The EVALUATION payload then
      sets ``replaces_stream: true`` and carries the final ``answer``,
      ``citations`` and ``confidence``; clients must show that answer in
      place of the streamed tokens, and must treat ``passed: false`` as an
      unverified answer.
    * Evaluator error → ``verdict: "ERROR"``, ``passed: false``.

    Only guardrails, benchmarks and persistence run after the stream closes.
    """
    logger.info(f"Streaming pipeline started. query={query!r} user_id={user_id!r}")
    start_time = time.monotonic()

    from app.auth.permissions import get_allowed_chunk_ids
    allowlist = get_allowed_chunk_ids(user_id)

    plan = await run_planner(query, user_id=user_id)
    gen_model, eval_model = model_router.route(plan.get("complexity"))
    logger.info(
        f"Stream routing: complexity={plan.get('complexity')} "
        f"generator={gen_model} evaluator={eval_model}"
    )

    chunks = hybrid_search(
        query=plan.get("expanded_query", query),
        top_k=6,
        allowlist=allowlist,
    )
    logger.info(f"Stream: retrieved {len(chunks)} chunks")

    generated: dict = {}
    async for token in run_generator_stream(
        query, plan, chunks, model=gen_model
    ):
        if token.startswith("METADATA:"):
            try:
                generated = json.loads(token[9:].strip())
            except (json.JSONDecodeError, ValueError):
                generated = {}
        yield token

    # ── Evaluate before the stream closes ────────────────────────
    attempt = 1
    try:
        evaluation = await run_evaluator(
            query, plan, chunks, generated, model=eval_model
        )
        while evaluation["verdict"] != "PASS" and attempt < MAX_RETRIES + 1:
            critique = (
                evaluation.get("critique", "")
                or evaluation.get("fix_instruction", "Improve the response.")
            )
            logger.warning(f"Stream evaluator FAIL on attempt {attempt}. Critique: {critique}")
            attempt += 1
            generated = await run_generator(
                f"{query}\n\n[Previous attempt failed. Critique: {critique}]",
                plan, chunks, model=gen_model,
            )
            evaluation = await run_evaluator(
                query, plan, chunks, generated, model=eval_model
            )
    except Exception as exc:
        logger.error(f"Stream evaluation failed: {exc}")
        yield "EVALUATION: " + json.dumps({
            "verdict": "ERROR",
            "passed": False,
            "attempts": attempt,
            "replaces_stream": False,
            "scores": {},
            "critique": "Evaluation could not be completed; answer is unverified.",
        })
        return

    passed = evaluation["verdict"] == "PASS"
    replaced = attempt > 1
    payload: dict = {
        "verdict": evaluation["verdict"],
        "passed": passed,
        "attempts": attempt,
        "replaces_stream": replaced,
        "scores": evaluation.get("scores", {}),
        "critique": "" if passed else evaluation.get("critique", ""),
    }
    if replaced:
        payload.update({
            "answer": generated.get("response", ""),
            "citations": generated.get("citations", []),
            "confidence": generated.get("confidence", 0),
        })
    yield "EVALUATION: " + json.dumps(payload)

    asyncio.create_task(
        _post_stream_persist(
            query, plan, chunks, generated, evaluation, start_time, user_id
        )
    )
