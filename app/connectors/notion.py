"""
Notion connector — single workspace.

Fetches pages via Notion API, writes each page as a markdown file
with YAML frontmatter into ``<raw_dir>/``.  The normal ingestion pipeline
(scan_directory → chunker → embedder) then picks those files up.

Frontmatter fields preserved per file
--------------------------------------
source        : logical chunk source  ``notion/<page_id>``
page_id       : Notion page ID
title         : page title
url           : Notion page URL
created_time  : ISO-8601 page creation timestamp
last_edited   : ISO-8601 last-edited timestamp
author        : Notion user ID of the creator
members       : list of workspace member IDs  (RBAC seed)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from loguru import logger

from app.config import settings

# The notion_client import is guarded so the rest of the app can import this
# module on machines where notion-client is not installed (e.g. CI that doesn't
# run connector tests).
try:
    from notion_client import Client
    from notion_client.errors import APIResponseError
except ImportError:  # pragma: no cover
    Client = None  # type: ignore
    APIResponseError = Exception  # type: ignore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _page_id_to_filename(page_id: str) -> str:
    """``<page_id_with_underscores>.md`` — safe on every OS."""
    return f"{page_id.replace('-', '_')}.md"


def _extract_title(page: dict) -> str:
    """Extract plain text title from a Notion page object."""
    props = page.get("properties", {})
    for prop in props.values():
        if prop.get("type") == "title":
            rich_text = prop.get("title", [])
            return "".join(rt.get("plain_text", "") for rt in rich_text).strip()
    return page.get("id", "untitled")


def _blocks_to_markdown(blocks: list[dict]) -> str:
    """Convert a flat list of Notion block objects to plain markdown text."""
    lines: list[str] = []
    for block in blocks:
        btype = block.get("type", "")
        content = block.get(btype, {})
        rich_text = content.get("rich_text", [])
        text = "".join(rt.get("plain_text", "") for rt in rich_text).strip()
        if not text:
            continue
        if btype == "heading_1":
            lines.append(f"# {text}")
        elif btype == "heading_2":
            lines.append(f"## {text}")
        elif btype == "heading_3":
            lines.append(f"### {text}")
        elif btype == "bulleted_list_item":
            lines.append(f"- {text}")
        elif btype == "numbered_list_item":
            lines.append(f"1. {text}")
        elif btype == "to_do":
            checked = content.get("checked", False)
            box = "[x]" if checked else "[ ]"
            lines.append(f"- {box} {text}")
        elif btype == "code":
            lang = content.get("language", "")
            lines.append(f"```{lang}\n{text}\n```")
        elif btype == "quote":
            lines.append(f"> {text}")
        else:
            lines.append(text)
    return "\n\n".join(lines)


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

class NotionConnector:
    """Sync a Notion workspace into ``.raw/notion/`` markdown files."""

    def __init__(
        self,
        api_key: str = "",
        raw_dir: str = "",
    ) -> None:
        if Client is None:  # pragma: no cover
            raise RuntimeError(
                "notion-client is not installed.  Run: pip install notion-client"
            )
        self.api_key = api_key or settings.notion_api_key
        self.raw_dir = Path(raw_dir or settings.notion_raw_dir)
        self._client: Optional[Client] = None

    # Lazy client so tests can inject a mock before the first call
    @property
    def client(self) -> Client:
        if self._client is None:
            self._client = Client(auth=self.api_key)
        return self._client

    @client.setter
    def client(self, value: Client) -> None:
        self._client = value

    # ------------------------------------------------------------------

    def get_workspace_members(self) -> list[str]:
        members: list[str] = []
        cursor: Optional[str] = None
        while True:
            kwargs: dict = {"page_size": 100}
            if cursor:
                kwargs["start_cursor"] = cursor
            resp = self.client.users.list(**kwargs)
            members.extend(u["id"] for u in resp.get("results", []))
            if not resp.get("has_more"):
                break
            cursor = resp.get("next_cursor")
            if not cursor:
                break
        return members

    def fetch_pages(self) -> list[dict]:
        """Return all pages accessible to the integration."""
        pages: list[dict] = []
        cursor: Optional[str] = None
        while True:
            kwargs: dict = {
                "filter": {"property": "object", "value": "page"},
                "page_size": 100,
            }
            if cursor:
                kwargs["start_cursor"] = cursor
            resp = self.client.search(**kwargs)
            pages.extend(resp.get("results", []))
            if not resp.get("has_more"):
                break
            cursor = resp.get("next_cursor")
            if not cursor:
                break
        return pages

    def fetch_page_content(self, page_id: str) -> str:
        """Fetch and render all top-level blocks of a page as markdown."""
        blocks: list[dict] = []
        cursor: Optional[str] = None
        while True:
            kwargs: dict = {"block_id": page_id, "page_size": 100}
            if cursor:
                kwargs["start_cursor"] = cursor
            resp = self.client.blocks.children.list(**kwargs)
            blocks.extend(resp.get("results", []))
            if not resp.get("has_more"):
                break
            cursor = resp.get("next_cursor")
            if not cursor:
                break
        return _blocks_to_markdown(blocks)

    def page_to_filepath(self, page: dict) -> Path:
        page_id = page.get("id", "unknown")
        return self.raw_dir / _page_id_to_filename(page_id)

    def write_raw_file(
        self,
        page: dict,
        members: list[str],
    ) -> Path:
        page_id = page.get("id", "unknown")
        title = _extract_title(page)
        url = page.get("url", "")
        created_time = page.get("created_time", "")
        last_edited = page.get("last_edited_time", "")
        author = (page.get("created_by") or {}).get("id", "unknown")

        source = f"notion/{page_id}"
        fm = _render_frontmatter({
            "source": source,
            "page_id": page_id,
            "title": title,
            "url": url,
            "created_time": created_time,
            "last_edited": last_edited,
            "author": author,
            "members": members,
        })

        content = self.fetch_page_content(page_id)
        path = self.page_to_filepath(page)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{fm}\n\n{content}\n", encoding="utf-8")
        return path

    def sync(self) -> dict:
        """
        Full sync cycle for the workspace:

        1. Fetch all pages accessible to the integration.
        2. Write/overwrite raw markdown files.
        3. Delete raw files for pages no longer returned by the API.

        Returns a summary dict with ``written`` and ``deleted`` counts.
        The *next* ``ingest_directory`` run on ``raw_dir`` will call
        ``purge_stale_entries``, which removes the chunks from the vector
        store for any files deleted in step 3.
        """
        logger.info("Notion sync: fetching workspace pages")
        members = self.get_workspace_members()
        pages = self.fetch_pages()

        self.raw_dir.mkdir(parents=True, exist_ok=True)

        # Build set of expected filenames for this sync
        expected = {str(self.page_to_filepath(p)) for p in pages}

        # Remove stale files (pages removed from workspace since last sync)
        deleted_paths: list[Path] = []
        for existing in sorted(self.raw_dir.glob("*.md")):
            if str(existing) not in expected:
                existing.unlink(missing_ok=True)
                deleted_paths.append(existing)
                logger.info(f"Removed stale raw file: {existing.name}")

        # Write all current pages (overwrite is intentional: edits are captured)
        written = 0
        for page in pages:
            self.write_raw_file(page, members)
            written += 1

        logger.info(
            f"Notion sync complete: {written} written, {len(deleted_paths)} deleted"
        )
        return {
            "total_pages": len(pages),
            "written": written,
            "deleted": len(deleted_paths),
            "deleted_paths": [str(p) for p in deleted_paths],
        }
