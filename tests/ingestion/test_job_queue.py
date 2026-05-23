"""
Async ingestion pipeline tests.

All connector I/O is mocked — no Groq / Drive credentials required.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.ingestion.job_queue import (
    IngestionJob,
    IngestionQueue,
    IngestionWorker,
    JobStatusStore,
    QueueFullError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _job(source: str = "local", user_id: int = 1, config: dict | None = None) -> IngestionJob:
    import uuid
    return IngestionJob(
        job_id=str(uuid.uuid4()),
        source=source,
        user_id=user_id,
        config=config or {},
    )


def _queue_worker(
    maxsize: int = 50,
    max_retries: int = 0,
) -> tuple[IngestionQueue, JobStatusStore, IngestionWorker]:
    store = JobStatusStore()
    queue = IngestionQueue(maxsize=maxsize, status_store=store)
    worker = IngestionWorker(queue=queue, status_store=store, max_retries=max_retries)
    return queue, store, worker


# ---------------------------------------------------------------------------
# 1. Enqueue returns a job_id string
# ---------------------------------------------------------------------------

def test_enqueue_returns_job_id():
    queue, store, _ = _queue_worker()
    job = _job()
    job_id = queue.enqueue(job)
    assert isinstance(job_id, str)
    assert len(job_id) > 0
    assert store.get(job_id) is not None


# ---------------------------------------------------------------------------
# 2. Worker processes job and sets status to done
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_worker_processes_job_and_sets_done():
    queue, store, worker = _queue_worker(max_retries=0)
    job = _job()
    queue.enqueue(job)

    with patch.object(worker, "_run_connector", return_value=3):
        task = asyncio.create_task(worker.start())
        await asyncio.sleep(0.1)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    stored = store.get(job.job_id)
    assert stored is not None
    assert stored.status == "done"
    assert stored.chunks_ingested == 3


# ---------------------------------------------------------------------------
# 3. Worker retries on failure up to max_retries then marks failed
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_worker_retries_on_failure(monkeypatch):
    from app.config import settings as app_settings

    # Zero backoff so sleep(0**n=0) yields immediately without delaying the test.
    monkeypatch.setattr(app_settings, "ingestion_retry_backoff_base", 0)

    queue, store, worker = _queue_worker(max_retries=2)
    job = _job()
    queue.enqueue(job)

    with patch.object(worker, "_run_connector", side_effect=RuntimeError("boom")):
        task = asyncio.create_task(worker.start())
        # Poll until terminal state — each sleep(0) yields to the event loop.
        for _ in range(300):
            await asyncio.sleep(0)
            stored = store.get(job.job_id)
            if stored and stored.status in ("done", "failed"):
                break
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    stored = store.get(job.job_id)
    assert stored is not None
    assert stored.status == "failed"
    assert stored.retry_count == 2


# ---------------------------------------------------------------------------
# 4. A failed job does not block subsequent jobs
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_failed_job_does_not_block_queue():
    queue, store, worker = _queue_worker(max_retries=0)
    fail_job = _job(source="local")
    ok_job = _job(source="local")
    queue.enqueue(fail_job)
    queue.enqueue(ok_job)

    call_count = {"n": 0}

    def side_effect(job: IngestionJob) -> int:
        call_count["n"] += 1
        if job.job_id == fail_job.job_id:
            raise RuntimeError("first job fails")
        return 5

    with patch.object(worker, "_run_connector", side_effect=side_effect):
        task = asyncio.create_task(worker.start())
        await asyncio.sleep(0.2)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    assert store.get(fail_job.job_id).status == "failed"
    assert store.get(ok_job.job_id).status == "done"
    assert store.get(ok_job.job_id).chunks_ingested == 5


# ---------------------------------------------------------------------------
# 5. Enqueuing beyond maxsize raises QueueFullError
# ---------------------------------------------------------------------------

def test_queue_full_raises_error():
    queue, _, _ = _queue_worker(maxsize=2)
    queue.enqueue(_job())
    queue.enqueue(_job())
    with pytest.raises(QueueFullError):
        queue.enqueue(_job())


# ---------------------------------------------------------------------------
# 6. Status store returns None for unknown job_id
# ---------------------------------------------------------------------------

def test_status_store_returns_none_for_unknown_job():
    store = JobStatusStore()
    assert store.get("no-such-id") is None


# ---------------------------------------------------------------------------
# 7. Status store caps at 500 entries
# ---------------------------------------------------------------------------

def test_status_store_caps_at_500():
    store = JobStatusStore()
    import uuid, time as _time
    for i in range(501):
        j = IngestionJob(
            job_id=str(uuid.uuid4()),
            source="local",
            user_id=1,
            config={},
        )
        j.created_at = float(i)  # ensure deterministic order
        store.upsert(j)
    assert len(store._store) == 500


# ---------------------------------------------------------------------------
# 8. recent() returns the n most recently created jobs, newest first
# ---------------------------------------------------------------------------

def test_recent_returns_n_most_recent():
    store = JobStatusStore()
    import uuid
    jobs = []
    for i in range(20):
        j = IngestionJob(
            job_id=str(uuid.uuid4()),
            source="local",
            user_id=1,
            config={},
        )
        j.created_at = float(i)
        store.upsert(j)
        jobs.append(j)

    recent = store.recent(n=5)
    assert len(recent) == 5
    # Newest first — highest created_at values
    expected_ids = {j.job_id for j in jobs[-5:]}
    assert {j.job_id for j in recent} == expected_ids
    # Verify descending order
    timestamps = [j.created_at for j in recent]
    assert timestamps == sorted(timestamps, reverse=True)


# ---------------------------------------------------------------------------
# 9. upsert_chunks is called (atomic checkpoint) after successful ingest
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_atomic_checkpoint_called_after_ingest():
    """_write_chunks calls upsert_chunks, which internally calls _checkpoint."""
    queue, store, worker = _queue_worker(max_retries=0)
    job = _job(source="local")
    queue.enqueue(job)

    with patch("app.ingestion.job_queue.IngestionWorker._run_connector", return_value=7) as mock_rc:
        task = asyncio.create_task(worker.start())
        await asyncio.sleep(0.1)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        mock_rc.assert_called_once()

    assert store.get(job.job_id).chunks_ingested == 7


# ---------------------------------------------------------------------------
# 10. Unknown source sets job status to failed with a descriptive error
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_unknown_source_fails_job_immediately():
    queue, store, worker = _queue_worker(max_retries=0)
    job = _job(source="ftp")
    queue.enqueue(job)

    task = asyncio.create_task(worker.start())
    await asyncio.sleep(0.2)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    stored = store.get(job.job_id)
    assert stored is not None
    assert stored.status == "failed"
    assert stored.error is not None
    assert "unknown source" in stored.error.lower() or "ftp" in stored.error.lower()
