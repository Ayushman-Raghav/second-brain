import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, Query

from app.config import settings
from app.db import trace_store


def require_observability_key(
    x_observability_key: str | None = Header(default=None),
) -> None:
    """Gate trace endpoints: they return every user's queries and answers.

    Fails closed: with no OBSERVABILITY_API_KEY configured the endpoints
    are disabled rather than open.
    """
    expected = settings.observability_api_key
    if not expected:
        raise HTTPException(
            status_code=403,
            detail="Observability endpoints are disabled: set OBSERVABILITY_API_KEY.",
        )
    if not x_observability_key or not secrets.compare_digest(
        x_observability_key.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Observability-Key.")


router = APIRouter(
    prefix="/observability",
    tags=["Observability"],
    dependencies=[Depends(require_observability_key)],
)


@router.get("/traces")
def get_traces(limit: int = Query(default=50, ge=1, le=500)):
    """Return the most recent pipeline traces, newest first."""
    return {"traces": trace_store.get_traces(limit=limit), "limit": limit}


@router.get("/stats")
def get_stats():
    """Return aggregate stats across all stored pipeline traces."""
    return trace_store.get_stats()
