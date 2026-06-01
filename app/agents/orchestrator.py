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
from app.memory.guardrails import (
    ConfidenceGate, CompositeConfidence, DecayEngine, SourceType,
)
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


async def run_pipeline(query: str, user_id: str | None = None) -> dict:
    logger.info(f"Pipeline started for query: {query} user_id={user_id!r}")
    _start = time.monotonic()
    trace: list[dict] = []

    from app.auth.permissions import get_allowed_chunk_ids
    allowlist = get_allowed_chunk_ids(user_id)

    # ── Step 1: Planner ──────────────────────────────────────────
    plan = await run_planner(query, user_id=user_id)

    # ── Step 1b: Model Routing ────────────────────────────────────
    assignment = model_router.route(plan.get("complexity", "medium"))
    logger.info(
        f"Model routing: complexity={assignment.complexity} | "
        f"generator={assignment.generator_model} | evaluator={assignment.evaluator_model} | "
        f"estimated_savings={assignment.estimated_savings_pct}% | reason={assignment.reason}"
    )
    trace.append({
        "step": "model_routing",
        "attempt": 0,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tokens_used": 0,
        "result": (
            f"complexity:{assignment.complexity} "
            f"generator:{assignment.generator_model} "
            f"evaluator:{assignment.evaluator_model}"
        ),
        "critique": f"estimated_savings:{assignment.estimated_savings_pct}% reason:{assignment.reason}",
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

    for attempt in range(1, MAX_RETRIES + 2):  # attempts: 1, 2, 3
        logger.info(f"Generator attempt {attempt}/{MAX_RETRIES + 1}")

        generator_query = query
        if critique:
            generator_query = f"{query}\n\n[Previous attempt failed. Critique: {critique}]"

        generated = await run_generator(generator_query, plan, chunks, model=assignment.generator_model)
        trace.append({
            "step": "generation",
            "attempt": attempt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tokens_used": 0,
            "result": f"confidence:{generated.get('confidence', 0)}",
            "critique": "",
        })

        evaluation = await run_evaluator(query, plan, chunks, generated, model=assignment.evaluator_model)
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
    gate = ConfidenceGate()
    decay = DecayEngine()
    guardrails_ts = datetime.now(timezone.utc).isoformat()
    prototype = {
        "source_type": SourceType.generated.value,
        "ingested_at": guardrails_ts,
    }
    freshness = decay.freshness_score(prototype)
    citations = generated.get("citations", [])
    composite_score = CompositeConfidence(
        retrieval_score=min(len(chunks) / 6, 1.0) if chunks else 0.0,
        citation_density=min(len(citations) / max(len(chunks), 1), 1.0),
        evaluator_score=grounding,
        freshness_score=freshness,
        source_agreement=(
            min(evaluation.get("scores", {}).get("source_coverage", 0) / len(chunks), 1.0)
            if chunks else 0.0
        ),
    ).composite()
    gate_pass = passed and gate.should_ingest(prototype, composite_score)
    logger.info(
        f"Guardrails: composite={composite_score} gate={'pass' if gate_pass else 'reject'} "
        f"freshness={freshness} source_type={SourceType.generated.value}"
    )
    trace.append({
        "step": "guardrails",
        "attempt": attempt,
        "timestamp": guardrails_ts,
        "tokens_used": 0,
        "result": f"gate:{'pass' if gate_pass else 'reject'} composite:{composite_score}",
        "critique": f"freshness:{freshness} source_type:{SourceType.generated.value}",
    })

    # ── Step 4c: Benchmarks ───────────────────────────────────────
    latency_ms = (time.monotonic() - _start) * 1000
    bm = run_benchmarks(
        query=query,
        response=generated,
        retrieved_chunks=chunks,
        latency_ms=latency_ms,
        complexity=plan.get("complexity", "medium"),
        source_type=SourceType.generated.value,
    )
    trace.append({
        "step": "benchmark",
        "attempt": attempt,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tokens_used": 0,
        "result": (
            f"recall@5:{bm.recall_at_5} faithfulness:{bm.faithfulness} "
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
    write_hot_cache(query, result)

    if gate_pass and grounding >= settings.eval_grounding_threshold:
        _file_answer(query, result["answer"], source_provenance)

    # ── Step 6: Observability ────────────────────────────────────
    trace_store.log_trace(query, result)

    return result


# ── Streaming pipeline ────────────────────────────────────────────────────────

async def _post_stream_eval(
    query: str,
    plan: dict,
    chunks: list[dict],
    generated: dict,
    assignment,
    start_time: float,
) -> None:
    """Run evaluator, guardrails, benchmarks, and persistence after streaming ends."""
    try:
        evaluation = await run_evaluator(
            query, plan, chunks, generated, model=assignment.evaluator_model
        )

        passed = evaluation["verdict"] == "PASS"
        failure_flag = not passed

        cited = set(generated.get("citations", []))
        source_provenance = list(dict.fromkeys(
            chunk["source"]
            for i, chunk in enumerate(chunks)
            if f"chunk_{i + 1}" in cited
        ))

        grounding = evaluation.get("scores", {}).get("grounding", 0.0)

        gate = ConfidenceGate()
        decay = DecayEngine()
        guardrails_ts = datetime.now(timezone.utc).isoformat()
        prototype = {
            "source_type": SourceType.generated.value,
            "ingested_at": guardrails_ts,
        }
        freshness = decay.freshness_score(prototype)
        citations = generated.get("citations", [])
        composite_score = CompositeConfidence(
            retrieval_score=min(len(chunks) / 6, 1.0) if chunks else 0.0,
            citation_density=min(len(citations) / max(len(chunks), 1), 1.0),
            evaluator_score=grounding,
            freshness_score=freshness,
            source_agreement=(
                min(evaluation.get("scores", {}).get("source_coverage", 0) / len(chunks), 1.0)
                if chunks else 0.0
            ),
        ).composite()
        gate_pass = passed and gate.should_ingest(prototype, composite_score)

        latency_ms = (time.monotonic() - start_time) * 1000
        bm = run_benchmarks(
            query=query,
            response=generated,
            retrieved_chunks=chunks,
            latency_ms=latency_ms,
            complexity=plan.get("complexity", "medium"),
            source_type=SourceType.generated.value,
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

        write_hot_cache(query, result)

        if gate_pass and grounding >= settings.eval_grounding_threshold:
            _file_answer(query, result["answer"], source_provenance)

        trace_store.log_trace(query, result)
        logger.info(
            f"Post-stream eval complete. passed={passed} "
            f"recall@5={bm.recall_at_5} composite={composite_score}"
        )
    except Exception as exc:
        logger.error(f"Post-stream eval failed: {exc}")


async def run_streaming_pipeline(
    query: str,
    user_id: str | None = None,
) -> AsyncGenerator[str, None]:
    """Streaming variant of run_pipeline.

    Yields raw generator tokens as they arrive, then a METADATA sentinel.
    Planner, retrieval, evaluator, and persistence run outside the token
    stream so the client sees output immediately.
    """
    logger.info(f"Streaming pipeline started. query={query!r} user_id={user_id!r}")
    start_time = time.monotonic()

    from app.auth.permissions import get_allowed_chunk_ids
    allowlist = get_allowed_chunk_ids(user_id)

    plan = await run_planner(query, user_id=user_id)
    assignment = model_router.route(plan.get("complexity", "medium"))
    logger.info(
        f"Stream routing: complexity={assignment.complexity} "
        f"generator={assignment.generator_model} evaluator={assignment.evaluator_model}"
    )

    chunks = hybrid_search(
        query=plan.get("expanded_query", query),
        top_k=6,
        allowlist=allowlist,
    )
    logger.info(f"Stream: retrieved {len(chunks)} chunks")

    generated: dict = {}
    async for token in run_generator_stream(
        query, plan, chunks, model=assignment.generator_model
    ):
        if token.startswith("METADATA:"):
            try:
                generated = json.loads(token[9:].strip())
            except (json.JSONDecodeError, ValueError):
                generated = {}
        yield token

    asyncio.create_task(
        _post_stream_eval(query, plan, chunks, generated, assignment, start_time)
    )
