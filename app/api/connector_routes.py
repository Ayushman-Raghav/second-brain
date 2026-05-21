from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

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
