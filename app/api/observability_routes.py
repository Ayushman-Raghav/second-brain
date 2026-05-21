from fastapi import APIRouter, Query

from app.db import trace_store

router = APIRouter(prefix="/observability", tags=["Observability"])


@router.get("/traces")
def get_traces(limit: int = Query(default=50, ge=1, le=500)):
    """Return the most recent pipeline traces, newest first."""
    return {"traces": trace_store.get_traces(limit=limit), "limit": limit}


@router.get("/stats")
def get_stats():
    """Return aggregate stats across all stored pipeline traces."""
    return trace_store.get_stats()
