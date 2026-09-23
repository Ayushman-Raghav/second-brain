"""Health check endpoints.

GET /health       — liveness probe (no deps, always <5ms)
GET /health/ready — readiness probe (checks turbovec, embedder, queue, groq)
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.config import settings
from app.db.turbovec_store import EMBEDDING_DIMS, get_index
from app.ingestion.embedder import embed_texts

router = APIRouter(tags=["Health"])


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@router.get("/health")
async def liveness():
    """Liveness probe — tells the platform the process is alive."""
    return {"status": "ok", "timestamp": _now()}


@router.get("/health/ready")
async def readiness(request: Request):
    """Readiness probe — checks all critical components."""
    checks: dict[str, str] = {}

    # turbovec
    try:
        index = get_index()
        _ = len(index)
        checks["turbovec"] = "ok"
    except Exception:
        checks["turbovec"] = "error"

    # embedder
    try:
        vectors = await asyncio.to_thread(embed_texts, ["health check"])
        if len(vectors) == 1 and len(vectors[0]) == EMBEDDING_DIMS[settings.embedding_model]:
            checks["embedder"] = "ok"
        else:
            checks["embedder"] = "error"
    except Exception:
        checks["embedder"] = "error"

    # ingestion queue
    try:
        queue = getattr(request.app.state, "ingestion_queue", None)
        if queue is None:
            checks["ingestion_queue"] = "error"
        else:
            warn_at = settings.ingestion_queue_maxsize * settings.health_queue_warn_threshold
            checks["ingestion_queue"] = (
                "degraded" if queue.size() >= warn_at else "ok"
            )
    except Exception:
        checks["ingestion_queue"] = "error"

    # groq (key presence only — no real API call)
    try:
        checks["groq"] = "ok" if settings.groq_api_key else "error"
    except Exception:
        checks["groq"] = "error"

    overall = "ready" if all(v == "ok" for v in checks.values()) else "degraded"
    status_code = 200 if overall == "ready" else 503

    return JSONResponse(
        status_code=status_code,
        content={
            "status": overall,
            "timestamp": _now(),
            "checks": checks,
        },
    )
