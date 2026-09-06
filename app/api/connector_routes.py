from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.config import settings

router = APIRouter(prefix="/connectors", tags=["Connectors"])


class SlackSyncRequest(BaseModel):
    channel_id: str | None = None
    limit: int = 200


class ResyncMembersRequest(BaseModel):
    channel_id: str | None = None


@router.post("/slack/sync")
def slack_sync(body: SlackSyncRequest = SlackSyncRequest()):
    """Fetch messages from a Slack channel and write raw files to .raw/slack/.

    After this call, POST /ingest/directory with ``{"directory": ".raw/slack"}``
    to push the messages into the vector store.
    """
    try:
        from app.connectors.slack import SlackConnector
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    try:
        connector = SlackConnector(channel_id=body.channel_id or "")
        return connector.sync(limit=body.limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Slack API error: {exc}")


@router.post("/slack/resync-members")
def slack_resync_members(body: ResyncMembersRequest = ResyncMembersRequest()):
    """Re-fetch channel members and flush the RBAC allowlist cache.

    Call after adding or removing users from a private channel to reduce
    the eventual-consistency window below the default resync interval.
    """
    try:
        from app.connectors.slack import SlackConnector
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    from app.auth.permissions import invalidate

    try:
        connector = SlackConnector(channel_id=body.channel_id or "")
        members = connector.get_channel_members()
        invalidate()
        return {"status": "ok", "members_fetched": len(members)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Slack API error: {exc}")


class NotionSyncRequest(BaseModel):
    pass


class NotionResyncMembersRequest(BaseModel):
    pass


@router.post("/notion/sync")
def notion_sync(body: NotionSyncRequest = NotionSyncRequest()):
    """Fetch pages from a Notion workspace and write raw files to .raw/notion/.

    After this call, POST /ingest/directory with ``{"directory": ".raw/notion"}``
    to push the pages into the vector store.
    """
    try:
        from app.connectors.notion import NotionConnector
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    try:
        connector = NotionConnector()
        return connector.sync()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Notion API error: {exc}")


@router.post("/notion/resync-members")
def notion_resync_members(body: NotionResyncMembersRequest = NotionResyncMembersRequest()):
    """Re-fetch workspace members and flush the RBAC allowlist cache.

    Call after adding or removing users from the Notion workspace to reduce
    the eventual-consistency window below the default resync interval.
    """
    try:
        from app.connectors.notion import NotionConnector
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    from app.auth.permissions import invalidate

    try:
        connector = NotionConnector()
        members = connector.get_workspace_members()
        invalidate()
        return {"status": "ok", "members_fetched": len(members)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Notion API error: {exc}")


# ── GitHub connector ──────────────────────────────────────────────────────────

class GitHubSyncRequest(BaseModel):
    repos: list[str] | None = None
    days_back: int = 90
    max_prs: int = 100


@router.post("/github/sync")
def github_sync(body: GitHubSyncRequest = GitHubSyncRequest()):
    """Ingest README, merged PRs, and recent commits from GitHub repositories.

    Chunks are embedded and stored directly in turbovec (no raw files written).
    Only runs if GITHUB_TOKEN is configured.  Repos default to GITHUB_REPOS
    from settings but can be overridden per-call via the request body.
    """
    if not settings.github_token:
        raise HTTPException(
            status_code=400,
            detail="GITHUB_TOKEN is not configured. Set it in .env or environment.",
        )

    repos = body.repos or settings.github_repos
    if not repos:
        raise HTTPException(
            status_code=400,
            detail="No repos specified. Pass repos in the request body or set GITHUB_REPOS.",
        )

    try:
        from app.ingestion.github_connector import ingest as github_ingest
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    try:
        gh_chunks = github_ingest({
            "github_token": settings.github_token,
            "repos": repos,
            "days_back": body.days_back,
            "max_prs": body.max_prs,
        })
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"GitHub API error: {exc}")

    if not gh_chunks:
        return {"status": "ok", "chunks_stored": 0, "repos": repos}

    from app.ingestion.chunker import chunk_text
    from app.ingestion.embedder import embed_texts
    from app.ingestion.file_connector import stable_chunk_id
    from app.db.turbovec_store import upsert_chunks, delete_by_source
    from app.retrieval.searcher import update_bm25_corpus

    all_sub: list[dict] = []
    for gh in gh_chunks:
        for sc in chunk_text(gh["content"], gh["source"]):
            sc["source_type"] = gh["source_type"]
            sc["file_type"] = "github"
            sc["github_meta"] = {**gh["metadata"], "members": gh["members"]}
            all_sub.append(sc)

    vectors = embed_texts([c["text"] for c in all_sub])

    seen_sources: set[str] = set()
    for i, chunk in enumerate(all_sub):
        if chunk["source"] not in seen_sources:
            delete_by_source(chunk["source"])
            seen_sources.add(chunk["source"])
        chunk["id"] = stable_chunk_id(chunk["source"], chunk["chunk_index"])
        chunk["vector"] = vectors[i]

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

    return {"status": "ok", "chunks_stored": stored, "repos": repos}


# ── Google Drive connector ────────────────────────────────────────────────────

class GDriveSyncRequest(BaseModel):
    user_id: int
    folder_id: str | None = None


@router.post("/gdrive/sync")
def gdrive_sync(body: GDriveSyncRequest):
    """Ingest files from Google Drive for a specific user.

    Chunks are embedded and stored directly in turbovec.
    Requires credentials/gdrive_credentials.json (see credentials/README.md).
    """
    try:
        from app.ingestion.gdrive_connector import GoogleDriveConnector, ConfigurationError
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    try:
        connector = GoogleDriveConnector(user_id=body.user_id)
        gdrive_chunks = connector.ingest(folder_id=body.folder_id)
    except ConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Google Drive API error: {exc}")

    if not gdrive_chunks:
        return {"status": "ok", "chunks_stored": 0}

    from app.ingestion.chunker import chunk_text
    from app.ingestion.embedder import embed_texts
    from app.ingestion.file_connector import stable_chunk_id
    from app.db.turbovec_store import upsert_chunks, delete_by_source
    from app.retrieval.searcher import update_bm25_corpus

    all_sub: list[dict] = []
    for gdrive in gdrive_chunks:
        source = f"gdrive/{gdrive['metadata']['file_id']}"
        for sc in chunk_text(gdrive["content"], source):
            sc["source_type"] = "gdrive"
            sc["gdrive_meta"] = {
                **gdrive["metadata"],
                "members": [int(m) for m in gdrive["members"]],
            }
            all_sub.append(sc)

    vectors = embed_texts([c["text"] for c in all_sub])

    seen_sources: set[str] = set()
    for i, chunk in enumerate(all_sub):
        if chunk["source"] not in seen_sources:
            delete_by_source(chunk["source"])
            seen_sources.add(chunk["source"])
        chunk["id"] = stable_chunk_id(chunk["source"], chunk["chunk_index"])
        chunk["vector"] = vectors[i]
        chunk["file_type"] = "gdrive"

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

    return {"status": "ok", "chunks_stored": stored}


# ── Postgres connector ────────────────────────────────────────────────────────

@router.post("/postgres/sync")
def postgres_sync():
    """Ingest documents (and their access grants) from a Postgres database.

    Chunks are embedded and stored directly in turbovec (no raw files
    written). Requires DATABASE_URL to be configured.
    """
    if not settings.database_url:
        raise HTTPException(
            status_code=400,
            detail="DATABASE_URL is not configured. Set it in .env or environment.",
        )

    try:
        from app.ingestion.postgres_connector import ingest as postgres_ingest
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    try:
        pg_chunks = postgres_ingest({"database_url": settings.database_url})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Postgres error: {exc}")

    if not pg_chunks:
        return {"status": "ok", "chunks_stored": 0}

    from app.ingestion.chunker import chunk_text
    from app.ingestion.embedder import embed_texts
    from app.ingestion.file_connector import stable_chunk_id
    from app.db.turbovec_store import upsert_chunks, delete_by_source
    from app.retrieval.searcher import update_bm25_corpus

    all_sub: list[dict] = []
    for pg in pg_chunks:
        for sc in chunk_text(pg["content"], pg["source"]):
            sc["source_type"] = pg["source_type"]
            sc["file_type"] = "postgres"
            sc["postgres_meta"] = {**pg["metadata"], "members": pg["members"]}
            all_sub.append(sc)

    vectors = embed_texts([c["text"] for c in all_sub])

    seen_sources: set[str] = set()
    for i, chunk in enumerate(all_sub):
        if chunk["source"] not in seen_sources:
            delete_by_source(chunk["source"])
            seen_sources.add(chunk["source"])
        chunk["id"] = stable_chunk_id(chunk["source"], chunk["chunk_index"])
        chunk["vector"] = vectors[i]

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

    return {"status": "ok", "chunks_stored": stored}
