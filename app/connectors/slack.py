"""
Slack connector — single workspace, single channel.

Fetches messages via Slack Web API, writes each message as a markdown file
with YAML frontmatter into ``<raw_dir>/``.  The normal ingestion pipeline
(scan_directory → chunker → embedder) then picks those files up.

Frontmatter fields preserved per file
--------------------------------------
source        : logical chunk source  ``slack/<channel>/<ts>``
channel       : channel name (e.g. "general")
channel_id    : Slack channel ID (e.g. "C1234567890")
timestamp     : ISO-8601 message timestamp
thread_ts     : parent thread timestamp (equals ``message_ts`` for top-level)
message_ts    : this message's Slack timestamp
author        : Slack user/bot ID of the sender
members       : list of channel member IDs  (RBAC seed)
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from loguru import logger

from app.config import settings

# The slack_sdk import is guarded so the rest of the app can import this
# module on machines where slack-sdk is not installed (e.g. CI that doesn't
# run connector tests).
try:
    from slack_sdk import WebClient
    from slack_sdk.errors import SlackApiError
except ImportError:  # pragma: no cover
    WebClient = None  # type: ignore
    SlackApiError = Exception  # type: ignore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts_to_filename(channel_id: str, ts: str) -> str:
    """``C1234567_1234567890_000100.md`` — safe on every OS."""
    return f"{channel_id}_{ts.replace('.', '_')}.md"


def _ts_to_iso(ts: str) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()


def _render_frontmatter(data: dict) -> str:
    lines = ["---"]
    for k, v in data.items():
        if isinstance(v, list):
            lines.append(f"{k}:")
            for item in v:
                lines.append(f"  - {item}")
        else:
            # Escape colons in values that could confuse a YAML reader
            safe_v = str(v).replace(": ", ":  ")
            lines.append(f"{k}: {safe_v}")
    lines.append("---")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Connector
# ---------------------------------------------------------------------------

class SlackConnector:
    """Sync one Slack channel into ``.raw/slack/`` markdown files."""

    def __init__(
        self,
        bot_token: str = "",
        channel_id: str = "",
        raw_dir: str = "",
    ) -> None:
        if WebClient is None:  # pragma: no cover
            raise RuntimeError(
                "slack-sdk is not installed.  Run: pip install slack-sdk"
            )
        self.bot_token = bot_token or settings.slack_bot_token
        self.channel_id = channel_id or settings.slack_channel_id
        self.raw_dir = Path(raw_dir or settings.slack_raw_dir)
        self._client: Optional[WebClient] = None

    # Lazy client so tests can inject a mock before the first call
    @property
    def client(self) -> WebClient:
        if self._client is None:
            self._client = WebClient(token=self.bot_token)
        return self._client

    @client.setter
    def client(self, value: WebClient) -> None:
        self._client = value

    # ------------------------------------------------------------------

    def get_channel_info(self) -> dict:
        resp = self.client.conversations_info(channel=self.channel_id)
        ch = resp["channel"]
        return {
            "id": ch["id"],
            "name": ch.get("name", ch["id"]),
            "is_private": ch.get("is_private", False),
        }

    def get_channel_members(self) -> list[str]:
        members: list[str] = []
        cursor: Optional[str] = None
        while True:
            kwargs: dict = {"channel": self.channel_id, "limit": 200}
            if cursor:
                kwargs["cursor"] = cursor
            resp = self.client.conversations_members(**kwargs)
            members.extend(resp["members"])
            cursor = (resp.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                break
        return members

    def fetch_messages(
        self,
        limit: int = 200,
        oldest: Optional[str] = None,
    ) -> list[dict]:
        """Return up to *limit* non-bot, non-subtype messages, newest-first."""
        messages: list[dict] = []
        cursor: Optional[str] = None
        while True:
            kwargs: dict = {"channel": self.channel_id, "limit": min(limit, 200)}
            if cursor:
                kwargs["cursor"] = cursor
            if oldest:
                kwargs["oldest"] = oldest
            resp = self.client.conversations_history(**kwargs)
            batch = [
                m for m in resp.get("messages", [])
                if m.get("type") == "message" and not m.get("subtype")
            ]
            messages.extend(batch)
            if len(messages) >= limit or not resp.get("has_more"):
                break
            cursor = (resp.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                break
        return messages[:limit]

    def message_to_filepath(self, msg: dict) -> Path:
        ts = msg.get("ts", "0")
        return self.raw_dir / _ts_to_filename(self.channel_id, ts)

    def write_raw_file(
        self,
        msg: dict,
        channel_info: dict,
        members: list[str],
    ) -> Path:
        ts = msg.get("ts", "0")
        thread_ts = msg.get("thread_ts", ts)
        author = msg.get("user") or msg.get("bot_id", "unknown")
        text = msg.get("text", "").strip()

        source = f"slack/{channel_info['name']}/{ts}"
        fm = _render_frontmatter({
            "source": source,
            "channel": channel_info["name"],
            "channel_id": self.channel_id,
            "timestamp": _ts_to_iso(ts),
            "thread_ts": thread_ts,
            "message_ts": ts,
            "author": author,
            "members": members,
        })

        path = self.message_to_filepath(msg)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{fm}\n\n{text}\n", encoding="utf-8")
        return path

    def sync(self, limit: int = 200) -> dict:
        """
        Full sync cycle for one channel:

        1. Fetch current messages from Slack.
        2. Write/overwrite raw markdown files.
        3. Delete raw files for messages that no longer exist in Slack.

        Returns a summary dict with ``written`` and ``deleted`` counts.
        The *next* ``ingest_directory`` run on ``raw_dir`` will call
        ``purge_stale_entries``, which removes the chunks from the vector
        store for any files deleted in step 3.
        """
        logger.info(f"Slack sync: channel={self.channel_id}")
        channel_info = self.get_channel_info()
        members = self.get_channel_members()
        messages = self.fetch_messages(limit=limit)

        self.raw_dir.mkdir(parents=True, exist_ok=True)

        # Build set of expected filenames for this sync
        expected = {str(self.message_to_filepath(m)) for m in messages}

        # Remove stale files (messages deleted from Slack since last sync)
        deleted_paths: list[Path] = []
        for existing in sorted(self.raw_dir.glob(f"{self.channel_id}_*.md")):
            if str(existing) not in expected:
                existing.unlink(missing_ok=True)
                deleted_paths.append(existing)
                logger.info(f"Removed stale raw file: {existing.name}")

        # Write all current messages (overwrite is intentional: edits are captured)
        written = 0
        for msg in messages:
            self.write_raw_file(msg, channel_info, members)
            written += 1

        logger.info(
            f"Slack sync complete: {written} written, {len(deleted_paths)} deleted"
        )
        return {
            "channel": channel_info["name"],
            "total_messages": len(messages),
            "written": written,
            "deleted": len(deleted_paths),
            "deleted_paths": [str(p) for p in deleted_paths],
        }
