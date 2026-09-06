"""Postgres connector — documents + document_access as chunks.

Ingests rows from a ``documents`` table, one Chunk per row, with the row's
``document_access`` grantees carried as ``members`` for RBAC.

Interface
---------
ingest(config: dict) -> list[Chunk]

config keys:
    database_url : str   Postgres connection string (falls back to nothing —
                          the caller is responsible for supplying it, same
                          convention as github_connector.py's github_token)

Permission model
----------------
members = [user_id, ...] — every user_id present in document_access for that
document (the owner is always included; see scripts/seed_postgres_demo.py).
Stored as plain int; app/auth/permissions.py already casts to str for
comparison against the request's user_id, so no cast is needed here.
"""
from __future__ import annotations

from typing import TypedDict

from loguru import logger

# Guarded import — connector is optional; the rest of the app must import
# this module without psycopg2 installed (e.g. CI that skips connector tests).
try:
    import psycopg2
except ImportError:  # pragma: no cover
    psycopg2 = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

class ChunkMetadata(TypedDict):
    title: str
    owner_id: int
    created_at: str


class Chunk(TypedDict):
    source: str
    content: str
    source_type: str
    metadata: ChunkMetadata
    members: list[int]


# ---------------------------------------------------------------------------
# Module-level entry point
# ---------------------------------------------------------------------------

def ingest(config: dict) -> list[Chunk]:
    """Ingest all rows from the ``documents`` table as one Chunk each.

    For every document, queries document_access separately to get the full
    list of user_ids with access. Errors are not swallowed per-row (unlike
    github_connector's per-repo tolerance) — a Postgres outage mid-ingest
    should fail loudly rather than silently return a partial corpus.
    """
    if psycopg2 is None:
        raise RuntimeError(
            "psycopg2-binary is not installed.  Run: pip install psycopg2-binary"
        )

    database_url = config.get("database_url", "")
    if not database_url:
        raise RuntimeError("database_url is required (pass it in config or via settings.database_url)")

    chunks: list[Chunk] = []
    conn = psycopg2.connect(database_url)
    try:
        with conn.cursor() as docs_cur:
            docs_cur.execute("SELECT id, title, body, owner_id, created_at FROM documents")
            documents = docs_cur.fetchall()

        with conn.cursor() as access_cur:
            for doc_id, title, body, owner_id, created_at in documents:
                access_cur.execute(
                    "SELECT user_id FROM document_access WHERE document_id = %s",
                    (doc_id,),
                )
                members = [row[0] for row in access_cur.fetchall()]

                chunks.append(Chunk(
                    source=f"postgres/documents/{doc_id}",
                    content=f"{title}\n\n{body}",
                    source_type="postgres",
                    metadata=ChunkMetadata(
                        title=title,
                        owner_id=owner_id,
                        created_at=str(created_at),
                    ),
                    members=members,
                ))
    finally:
        conn.close()

    logger.info(f"Postgres: ingested {len(chunks)} document chunks")
    return chunks
