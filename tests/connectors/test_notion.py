"""
Notion connector frontmatter round-trip tests — no live Notion API calls.

Notion had zero frontmatter coverage before this (flagged in recon). These
mirror test_slack.py's write_raw_file -> parse_frontmatter pattern, focused
on the fields the YAML frontmatter parser fix (custom SafeLoader + safe_dump)
needs to keep as plain strings: page_id, created_time, last_edited.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.connectors.notion import NotionConnector
from app.ingestion.file_connector import parse_frontmatter

PAGE_ID = "367cadf5-ffbf-807c-8ae5-e44f87634419"
MEMBERS = ["notion-user-aaa", "notion-user-bbb"]

PAGE = {
    "id": PAGE_ID,
    "url": "https://www.notion.so/Q3-Roadmap-367cadf5ffbf807c8ae5e44f87634419",
    "created_time": "2026-05-20T10:00:00.000Z",
    "last_edited_time": "2026-05-21T09:30:00.000Z",
    "created_by": {"id": "notion-user-aaa"},
    "properties": {
        "title": {"type": "title", "title": [{"plain_text": "Q3 Roadmap"}]},
    },
}


def _make_client() -> MagicMock:
    client = MagicMock()
    client.blocks.children.list.return_value = {"results": [], "has_more": False}
    return client


@pytest.fixture()
def connector(tmp_path) -> NotionConnector:
    c = NotionConnector(api_key="test-key", raw_dir=str(tmp_path / ".raw" / "notion"))
    c.client = _make_client()
    return c


def test_write_raw_file_frontmatter_fields(connector):
    path = connector.write_raw_file(PAGE, MEMBERS)

    fm = parse_frontmatter(path.read_text())
    assert fm["page_id"] == PAGE_ID
    assert fm["title"] == "Q3 Roadmap"
    assert fm["author"] == "notion-user-aaa"
    assert fm["source"] == f"notion/{PAGE_ID}"


def test_write_raw_file_preserves_members(connector):
    path = connector.write_raw_file(PAGE, MEMBERS)

    fm = parse_frontmatter(path.read_text())
    assert isinstance(fm["members"], list)
    assert set(fm["members"]) == set(MEMBERS)


def test_page_id_survives_as_str(connector):
    """page_id is a UUID string. It was already safe from PyYAML's default
    resolvers (no digit-only prefix), but this file had zero frontmatter
    coverage before — assert it explicitly now."""
    path = connector.write_raw_file(PAGE, MEMBERS)

    fm = parse_frontmatter(path.read_text())
    assert isinstance(fm["page_id"], str)
    assert fm["page_id"] == PAGE_ID


def test_created_time_and_last_edited_survive_as_str(connector):
    """created_time/last_edited are ISO 8601 strings that PyYAML's default
    resolver would coerce to datetime.datetime. Confirm the custom loader
    keeps them as str."""
    path = connector.write_raw_file(PAGE, MEMBERS)

    fm = parse_frontmatter(path.read_text())
    assert isinstance(fm["created_time"], str)
    assert isinstance(fm["last_edited"], str)
    assert fm["created_time"] == PAGE["created_time"]
    assert fm["last_edited"] == PAGE["last_edited_time"]
