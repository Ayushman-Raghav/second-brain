import asyncio
import uuid

from fastapi import APIRouter, UploadFile, File, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pathlib import Path
import shutil
import tempfile
from loguru import logger
from openai import RateLimitError

from app.api.limiter import limiter
from app.config import settings
from app.db.turbovec_store import get_index
from app.ingestion.file_connector import (
    extract_text, scan_directory, read_frontmatter,
)
from app.ingestion.chunker import chunk_text
from app.ingestion.store import store_chunks
from app.ingestion.manifest import (
    compute_file_hash,
    is_unchanged,
    load_manifest,
    save_manifest,
    record_ingestion,
    purge_stale_entries,
)
from app.retrieval.searcher import hybrid_search, clear_bm25_corpus
from app.agents.orchestrator import run_pipeline, run_streaming_pipeline

router = APIRouter()


# ── Models ────────────────────────────────────────────────────────────────────

class IngestDirRequest(BaseModel):
    directory: str | None = None
    force: bool = False


class IngestJobRequest(BaseModel):
    source: str           # "gdrive"|"github"|"slack"|"notion"|"local"
    user_id: int
    config: dict = {}


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    use_bm25: bool = True


class AskRequest(BaseModel):
    query: str
    user_id: str | None = None
    benchmark_mode: bool = False


# ── Helpers ───────────────────────────────────────────────────────────────────

def _ingest_file(
    path: Path,
    source_name: str | None = None,
    force: bool = False,
    manifest: dict | None = None,
) -> dict:
    # Prefer an explicit override; for markdown files fall back to frontmatter source.
    if source_name is not None:
        source = source_name
        fm: dict = {}
    elif path.suffix.lower() == ".md":
        fm = read_frontmatter(path)
        source = fm.get("source") or path.name
    else:
        fm = {}
        source = path.name

    if manifest is not None and not force:
        if is_unchanged(path, manifest):
            logger.info(f"Skipping '{source}': unchanged since last ingest")
            return {"source": source, "chunks_stored": 0, "status": "skipped - unchanged"}

    file_hash = compute_file_hash(path) if manifest is not None else None

    text = extract_text(path)
    if not text:
        return {"source": source, "chunks_stored": 0, "status": "skipped - no text"}

    chunks = chunk_text(text, source)
    if not chunks:
        return {"source": source, "chunks_stored": 0, "status": "skipped - empty chunks"}

    # Derive connector-specific metadata from frontmatter if present
    slack_meta: dict | None = None
    notion_meta: dict | None = None
    bench_meta: dict | None = None
    if fm.get("channel_id"):
        source_type = "slack"
        slack_meta = {
            "channel_id": fm.get("channel_id", ""),
            "channel": fm.get("channel", ""),
            "thread_ts": fm.get("thread_ts", ""),
            "message_ts": fm.get("message_ts", ""),
            "author": fm.get("author", ""),
            "timestamp": fm.get("timestamp", ""),
            "members": fm.get("members", []),
        }
    elif fm.get("page_id"):
        source_type = "notion"
        notion_meta = {
            "page_id": fm.get("page_id", ""),
            "title": fm.get("title", ""),
            "url": fm.get("url", ""),
            "created_time": fm.get("created_time", ""),
            "last_edited": fm.get("last_edited", ""),
            "author": fm.get("author", ""),
            "members": fm.get("members", []),
        }
    elif fm.get("source_type") in {
        "confluence", "gmail", "linear",
        "hubspot", "fireflies", "jira",
    }:
        source_type = fm["source_type"]
        bench_meta = {"members": fm.get("members", [])}
    else:
        source_type = "document"

    for chunk in chunks:
        chunk["file_type"] = path.suffix.lstrip(".")
        chunk["source_type"] = source_type
        if slack_meta:
            chunk["slack_meta"] = slack_meta
        if notion_meta:
            chunk["notion_meta"] = notion_meta
        if bench_meta:
            chunk["bench_meta"] = bench_meta

    stored = store_chunks(chunks)

    if manifest is not None and file_hash is not None:
        chunk_ids = [int(c["id"]) for c in chunks]
        record_ingestion(path, file_hash, chunk_ids, manifest, source=source)

    logger.info(f"Ingested '{source}': {stored} chunks")
    return {"source": source, "chunks_stored": stored, "status": "ok"}


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/ingest/file", tags=["Ingestion"])
async def ingest_uploaded_file(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)
    try:
        return await asyncio.to_thread(_ingest_file, tmp_path, source_name=file.filename)
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/ingest/directory", tags=["Ingestion"])
async def ingest_directory(body: IngestDirRequest = IngestDirRequest()):
    directory = body.directory or settings.data_dir
    files = scan_directory(directory)
    if not files:
        raise HTTPException(status_code=404, detail=f"No supported files found in {directory}")

    manifest = load_manifest()

    # Remove chunks for files that existed before but have since been deleted.
    cleaned = purge_stale_entries(manifest, Path(directory).resolve())
    if cleaned:
        logger.info(f"Purged stale sources: {cleaned}")

    results = [
        await asyncio.to_thread(_ingest_file, path, force=body.force, manifest=manifest)
        for path in files
    ]
    save_manifest(manifest)
    return {"ingested": results, "cleaned_up": cleaned}


@router.post("/search", tags=["Retrieval"])
async def search(body: SearchRequest):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    results = hybrid_search(
        query=body.query,
        top_k=body.top_k,
        use_bm25=body.use_bm25,
    )
    return {"query": body.query, "results": results, "total": len(results)}


@router.get("/ask/stream", tags=["Agents"])
@limiter.limit(lambda: settings.rate_limit_ask)
async def ask_stream(
    request: Request,
    query: str = Query(..., description="The question to ask"),
    user_id: str | None = Query(default=None),
):
    """Stream generator tokens via Server-Sent Events.

    Planner and retrieval run first (non-streaming), then tokens from the
    generator are forwarded as SSE data events.  A METADATA event carries
    citations/confidence for the streamed answer.  The evaluator then runs
    before the stream closes and an EVALUATION event reports its verdict.
    If the streamed answer FAILed, the evaluator loop retries (3-attempt
    ceiling) and the EVALUATION event carries the replacement answer with
    ``replaces_stream: true``.  Treat ``passed: false`` as unverified.

    Compatible with browser EventSource and curl -N.
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    async def event_stream():
        async for token in run_streaming_pipeline(query, user_id=user_id):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/ask", tags=["Agents"])
@limiter.limit(lambda: settings.rate_limit_ask)
async def ask(request: Request, body: AskRequest):
    """
    Full agent pipeline: Planner → Retrieval → Generator → Evaluator
    Returns grounded answer with citations, confidence and evaluation scores.
    """
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    # benchmark_mode skips the Evaluator and its retry loop, so outside a
    # DEMO_MODE benchmark server it would let any caller get unverified answers.
    if body.benchmark_mode and not settings.demo_mode:
        raise HTTPException(
            status_code=403,
            detail="benchmark_mode is only allowed when DEMO_MODE is enabled",
        )
    try:
        result = await run_pipeline(
            body.query,
            user_id=body.user_id,
            benchmark_mode=body.benchmark_mode,
        )
    except RateLimitError as e:
        logger.warning(f"Rate limit on /ask after retry: {e}")
        raise HTTPException(status_code=503, detail="Rate limit exceeded — retry later")
    except Exception:
        logger.exception("Unhandled exception in /ask")
        raise HTTPException(status_code=500, detail="Internal pipeline error")
    return result


@router.get("/health", tags=["System"])
async def health():
    try:
        index = get_index()
        return {"status": "ok", "store": "turbovec", "vectors": len(index)}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Store unavailable: {e}")


@router.post("/ingest", tags=["Ingestion"], status_code=202)
@limiter.limit(lambda: settings.rate_limit_ingest)
async def enqueue_ingest_job(request: Request, body: IngestJobRequest):
    """Submit a connector ingestion job. Returns immediately with a job_id for polling."""
    from app.ingestion.job_queue import IngestionJob, QueueFullError

    queue = request.app.state.ingestion_queue
    job = IngestionJob(
        job_id=str(uuid.uuid4()),
        source=body.source,
        user_id=body.user_id,
        config=body.config,
    )
    try:
        job_id = queue.enqueue(job)
    except QueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc))

    return {"job_id": job_id, "status": "queued"}


@router.get("/ingest/status/{job_id}", tags=["Ingestion"])
async def get_ingest_job_status(job_id: str, request: Request):
    """Poll the status of an ingestion job."""
    status_store = request.app.state.ingestion_status
    job = status_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return {
        "job_id": job.job_id,
        "source": job.source,
        "status": job.status,
        "chunks_ingested": job.chunks_ingested,
        "retry_count": job.retry_count,
        "error": job.error,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
    }


@router.get("/ingest/queue", tags=["Ingestion"])
async def get_ingest_queue_health(request: Request):
    """Return current queue depth and recent job list."""
    queue = request.app.state.ingestion_queue
    status_store = request.app.state.ingestion_status
    recent = status_store.recent(n=20)
    return {
        "queue_size": queue.size(),
        "recent_jobs": [
            {
                "job_id": j.job_id,
                "source": j.source,
                "status": j.status,
                "chunks_ingested": j.chunks_ingested,
            }
            for j in recent
        ],
    }


# ── RAGAS evaluation routes ───────────────────────────────────────────────────

class RagasSampleRequest(BaseModel):
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str = ""


class RagasEvaluateRequest(BaseModel):
    samples: list[RagasSampleRequest]


@router.post("/ragas/evaluate", tags=["Evaluation"], status_code=200)
@limiter.limit("5/minute")
async def ragas_evaluate(request: Request, body: RagasEvaluateRequest):
    """Run RAGAS metrics over the provided samples.

    Returns mean faithfulness, answer_relevancy, context_precision, and
    context_recall (when ground_truth is supplied).  Uses Groq as the LLM
    and the local bge embeddings — no OpenAI key required.
    """
    if not settings.ragas_enabled:
        raise HTTPException(status_code=503, detail="RAGAS evaluation is disabled (ragas_enabled=false)")
    if not body.samples:
        raise HTTPException(status_code=400, detail="samples list cannot be empty")

    from app.evaluation.ragas_evaluator import RagasEvaluator, RagasSample

    evaluator = RagasEvaluator()
    samples = [
        RagasSample(
            question=s.question,
            answer=s.answer,
            contexts=s.contexts,
            ground_truth=s.ground_truth,
        )
        for s in body.samples
    ]
    result = await evaluator.evaluate_batch_async(samples)

    if result.error:
        raise HTTPException(status_code=502, detail=f"RAGAS evaluation error: {result.error}")

    return {
        "faithfulness": result.faithfulness,
        "answer_relevancy": result.answer_relevancy,
        "context_recall": result.context_recall,
        "context_precision": result.context_precision,
        "samples_evaluated": result.samples_evaluated,
    }


@router.get("/ragas/benchmark", tags=["Evaluation"])
@limiter.limit("1/hour")
async def ragas_benchmark(request: Request):
    """Run RAGAS over a fixed sample drawn from the ingested corpus.

    Capped at settings.ragas_sample_size items.  Intended for periodic
    regression runs — rate-limited to 1/hour to protect Groq quota.
    """
    if not settings.ragas_enabled:
        raise HTTPException(status_code=503, detail="RAGAS evaluation is disabled (ragas_enabled=false)")

    from app.retrieval.searcher import hybrid_search
    from app.agents.orchestrator import run_pipeline
    from app.evaluation.ragas_evaluator import RagasEvaluator, RagasSample

    benchmark_queries: list[tuple[str, str]] = [
        (
            "What is the evaluator retry ceiling?",
            "3",
        ),
        (
            "What embedding model does Second Brain use?",
            "BAAI/bge-base-en-v1.5",
        ),
        (
            "What is the chunk size configuration?",
            "512 tokens with 64 token overlap",
        ),
        (
            "What models does the model router use for simple versus complex queries?",
            "simple uses llama-3.1-8b-instant, complex uses llama-3.3-70b-versatile",
        ),
        (
            "What happens if the turbovec index file is written to directly without the atomic checkpoint pattern?",
            "index corruption on crash",
        ),
    ][: settings.ragas_sample_size]

    samples = []
    for query, ground_truth in benchmark_queries:
        try:
            result = await run_pipeline(query)
            contexts = [c.get("text", "") for c in result.get("sources", [])]
            samples.append(
                RagasSample(
                    question=query,
                    answer=result.get("answer", ""),
                    contexts=contexts or [""],
                    ground_truth=ground_truth,
                )
            )
        except Exception as exc:
            logger.warning(f"Benchmark query failed: {query!r} — {exc}")

    if not samples:
        raise HTTPException(status_code=502, detail="No benchmark samples could be generated")

    evaluator = RagasEvaluator()
    result = await evaluator.evaluate_batch_async(samples)

    if result.error:
        raise HTTPException(status_code=502, detail=f"RAGAS benchmark error: {result.error}")

    return {
        "faithfulness": result.faithfulness,
        "answer_relevancy": result.answer_relevancy,
        "context_recall": result.context_recall,
        "context_precision": result.context_precision,
        "samples_evaluated": result.samples_evaluated,
        "queries_run": len(samples),
    }


@router.delete("/collection/reset", tags=["System"])
async def reset_collection():
    import app.db.turbovec_store as tvs
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    clear_bm25_corpus()
    return {"status": "reset complete", "store": "turbovec"}
