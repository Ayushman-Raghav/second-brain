"""Async ingestion pipeline.

Components
----------
IngestionJob       — dataclass describing one job
JobStatusStore     — in-memory job state, capped at 500
QueueFullError     — raised when the queue is at maxsize
IngestionQueue     — asyncio.Queue wrapper with status tracking
IngestionWorker    — single consumer; enforces single-writer rule

Architecture note
-----------------
One worker. Always.  The single-worker constraint is the single-writer
guarantee for turbovec.  Do not add more workers without solving the
concurrent-write problem in turbovec_store.py first.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field

from loguru import logger

from app.config import settings


# ---------------------------------------------------------------------------
# Job dataclass
# ---------------------------------------------------------------------------

@dataclass
class IngestionJob:
    job_id: str
    source: str          # "gdrive"|"github"|"slack"|"notion"|"local"
    user_id: int         # uint64 owner
    config: dict         # connector-specific params

    status: str = "queued"          # queued → running → done | failed
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    chunks_ingested: int = 0
    error: str | None = None
    retry_count: int = 0


# ---------------------------------------------------------------------------
# Status store
# ---------------------------------------------------------------------------

class JobStatusStore:
    """In-memory job status dict, capped at MAX_JOBS entries."""

    MAX_JOBS = 500

    def __init__(self) -> None:
        self._store: dict[str, IngestionJob] = {}

    def get(self, job_id: str) -> IngestionJob | None:
        return self._store.get(job_id)

    def upsert(self, job: IngestionJob) -> None:
        self._store[job.job_id] = job
        if len(self._store) > self.MAX_JOBS:
            # Drop the oldest job(s)
            oldest = sorted(self._store.values(), key=lambda j: j.created_at)
            for old in oldest[: len(self._store) - self.MAX_JOBS]:
                self._store.pop(old.job_id, None)

    def recent(self, n: int = 50) -> list[IngestionJob]:
        """Return the n most recently created jobs, newest first."""
        jobs = sorted(self._store.values(), key=lambda j: j.created_at, reverse=True)
        return jobs[:n]


# ---------------------------------------------------------------------------
# Queue
# ---------------------------------------------------------------------------

class QueueFullError(Exception):
    """Raised when enqueue() is called on a full queue."""


class IngestionQueue:
    """Thin asyncio.Queue wrapper that also updates the status store."""

    def __init__(
        self,
        maxsize: int | None = None,
        status_store: JobStatusStore | None = None,
    ) -> None:
        size = maxsize if maxsize is not None else settings.ingestion_queue_maxsize
        self._queue: asyncio.Queue[IngestionJob] = asyncio.Queue(maxsize=size)
        self._status_store = status_store or JobStatusStore()

    def enqueue(self, job: IngestionJob) -> str:
        """Put job on queue; raise QueueFullError if at capacity."""
        if self._queue.full():
            raise QueueFullError(
                f"Ingestion queue is full (maxsize={self._queue.maxsize}). "
                "Retry after some jobs complete."
            )
        self._queue.put_nowait(job)
        self._status_store.upsert(job)
        return job.job_id

    def size(self) -> int:
        return self._queue.qsize()

    def is_empty(self) -> bool:
        return self._queue.empty()


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

class IngestionWorker:
    """Single-consumer worker — the serialization point for turbovec writes."""

    def __init__(
        self,
        queue: IngestionQueue,
        status_store: JobStatusStore,
        max_retries: int | None = None,
    ) -> None:
        self._queue = queue
        self._status_store = status_store
        self._max_retries = (
            max_retries if max_retries is not None else settings.ingestion_max_retries
        )

    # ------------------------------------------------------------------
    # Public

    async def start(self) -> None:
        """Consume jobs forever.  Cancel this task on shutdown."""
        logger.info("Ingestion worker started")
        while True:
            job = await self._queue._queue.get()
            try:
                await self._process(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(f"Worker: unexpected error for job {job.job_id}: {exc}")
                job.status = "failed"
                job.error = str(exc)
                job.finished_at = time.time()
                self._status_store.upsert(job)
            finally:
                self._queue._queue.task_done()

    # ------------------------------------------------------------------
    # Internal

    async def _process(self, job: IngestionJob) -> None:
        logger.info(
            f"Worker: starting job {job.job_id} source={job.source} "
            f"retry={job.retry_count}"
        )
        job.status = "running"
        job.started_at = time.time()
        self._status_store.upsert(job)

        try:
            # Run the connector synchronously. The worker is single-writer by
            # design (one asyncio.Queue consumer) so running in the event loop
            # is fine — and avoids thread-pool warm-up timing issues in tests.
            chunks_stored = self._run_connector(job)
            job.status = "done"
            job.finished_at = time.time()
            job.chunks_ingested = chunks_stored
            logger.info(
                f"Worker: job {job.job_id} done — {chunks_stored} chunks ingested"
            )
        except Exception as exc:
            logger.warning(f"Worker: job {job.job_id} failed (retry={job.retry_count}): {exc}")
            if job.retry_count < self._max_retries:
                job.retry_count += 1
                backoff = settings.ingestion_retry_backoff_base ** job.retry_count
                logger.info(
                    f"Worker: re-queuing job {job.job_id} "
                    f"retry={job.retry_count} backoff={backoff}s"
                )
                job.status = "queued"
                job.error = str(exc)
                self._status_store.upsert(job)
                await asyncio.sleep(backoff)
                try:
                    self._queue._queue.put_nowait(job)
                except asyncio.QueueFull:
                    # Queue filled up while we were sleeping — drop the retry
                    job.status = "failed"
                    job.error = f"Queue full during retry: {exc}"
                    job.finished_at = time.time()
                    logger.error(f"Worker: dropped retry for {job.job_id} — queue full")
            else:
                job.status = "failed"
                job.error = str(exc)
                job.finished_at = time.time()
                logger.error(
                    f"Worker: job {job.job_id} exhausted {self._max_retries} retries"
                )

        self._status_store.upsert(job)

    def _run_connector(self, job: IngestionJob) -> int:
        """Synchronous connector dispatch + turbovec write.

        Runs synchronously, directly on the event loop thread (see the
        comment in _process() — the worker is single-writer by design, so
        this is deliberate, not a thread pool). All imports are local so
        mocking works cleanly in tests. Returns the number of chunks stored.
        """
        # ── Connector dispatch ────────────────────────────────────────
        if job.source == "gdrive":
            from app.ingestion.gdrive_connector import GoogleDriveConnector
            connector = GoogleDriveConnector(user_id=job.user_id)
            raw_chunks = connector.ingest(**job.config)

        elif job.source == "github":
            from app.ingestion.github_connector import ingest as _gh_ingest
            raw_chunks = _gh_ingest({
                "github_token": job.config.get("github_token", ""),
                "repos": job.config.get("repos", []),
                "days_back": int(job.config.get("days_back", 90)),
                "max_prs": int(job.config.get("max_prs", 100)),
            })

        elif job.source == "postgres":
            from app.ingestion.postgres_connector import ingest as _pg_ingest
            raw_chunks = _pg_ingest({
                "database_url": job.config.get("database_url", "") or settings.database_url,
            })

        elif job.source == "local":
            return self._run_local_ingest(job)

        elif job.source in ("slack", "notion"):
            # These connectors sync to raw files — use /connectors/<source>/sync
            # then POST /ingest/directory to push files into turbovec.
            logger.warning(
                f"Source '{job.source}' uses file-based sync. "
                f"Call POST /connectors/{job.source}/sync then /ingest/directory."
            )
            return 0

        else:
            raise ValueError(f"Unknown source: '{job.source}'")

        # ── Write to turbovec ─────────────────────────────────────────
        return self._write_chunks(raw_chunks, job.source)

    def _write_chunks(self, raw_chunks: list, source_label: str) -> int:
        """Embed raw connector chunks and write to turbovec.

        Enforces the atomic checkpoint pattern: upsert_chunks() always calls
        _checkpoint() before returning, satisfying CLAUDE.md rule 3.
        """
        from app.ingestion.chunker import chunk_text
        from app.ingestion.embedder import embed_texts
        from app.ingestion.file_connector import stable_chunk_id
        from app.db.turbovec_store import upsert_chunks, delete_by_source
        from app.retrieval.searcher import update_bm25_corpus

        all_sub: list[dict] = []
        for chunk in raw_chunks:
            content = chunk.get("content", "")
            src = chunk.get("source", source_label)
            # Connectors may return a generic source ("gdrive"); derive per-file source.
            if src == "gdrive" and chunk.get("metadata", {}).get("file_id"):
                src = f"gdrive/{chunk['metadata']['file_id']}"

            for sc in chunk_text(content, src):
                sc["source_type"] = source_label
                sc["file_type"] = source_label
                meta = dict(chunk.get("metadata") or {})
                if chunk.get("members"):
                    meta["members"] = chunk["members"]
                if meta:
                    sc[f"{source_label}_meta"] = meta
                all_sub.append(sc)

        if not all_sub:
            return 0

        vectors = embed_texts([c["text"] for c in all_sub])

        seen_sources: set[str] = set()
        for i, sc in enumerate(all_sub):
            if sc["source"] not in seen_sources:
                delete_by_source(sc["source"])
                seen_sources.add(sc["source"])
            sc["id"] = stable_chunk_id(sc["source"], sc["chunk_index"])
            sc["vector"] = vectors[i]

        # upsert_chunks() calls _checkpoint() internally — atomic write guaranteed.
        stored = upsert_chunks(all_sub)

        update_bm25_corpus([
            {
                "text": c["text"],
                "source": c["source"],
                "chunk_index": c["chunk_index"],
                "source_type": c["source_type"],
            }
            for c in all_sub
        ])

        return stored

    def _run_local_ingest(self, job: IngestionJob) -> int:
        """Ingest a local directory into turbovec."""
        from pathlib import Path
        from app.ingestion.file_connector import scan_directory, extract_text
        from app.ingestion.chunker import chunk_text
        from app.ingestion.embedder import embed_texts
        from app.ingestion.file_connector import stable_chunk_id
        from app.db.turbovec_store import upsert_chunks, delete_by_source
        from app.retrieval.searcher import update_bm25_corpus

        directory = job.config.get("directory", settings.data_dir)
        files = scan_directory(directory)
        total = 0

        for path in files:
            p = Path(path)
            text = extract_text(p)
            if not text:
                continue
            sub_chunks = chunk_text(text, p.name)
            if not sub_chunks:
                continue
            vectors = embed_texts([c["text"] for c in sub_chunks])
            delete_by_source(p.name)
            for i, sc in enumerate(sub_chunks):
                sc["id"] = stable_chunk_id(sc["source"], sc["chunk_index"])
                sc["vector"] = vectors[i]
                sc["file_type"] = p.suffix.lstrip(".")
            total += upsert_chunks(sub_chunks)
            update_bm25_corpus([
                {"text": c["text"], "source": c["source"],
                 "chunk_index": c["chunk_index"], "source_type": "document"}
                for c in sub_chunks
            ])

        return total
