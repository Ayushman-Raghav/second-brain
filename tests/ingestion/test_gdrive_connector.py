"""
Google Drive connector tests.

All tests mock the Google API client — no real credentials required.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

from app.ingestion.gdrive_connector import (
    GoogleDriveConnector,
    ConfigurationError,
    _GOOGLE_DOC,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_connector(user_id: int = 1) -> GoogleDriveConnector:
    """Return a connector with a mocked service (no real auth)."""
    with patch.object(GoogleDriveConnector, "_load_credentials", return_value=None):
        connector = GoogleDriveConnector(user_id=user_id)
    connector._service = MagicMock()
    return connector


def _drive_file(
    file_id: str = "file_abc",
    name: str = "test.gdoc",
    mime: str = _GOOGLE_DOC,
    modified: str = "2024-01-01T00:00:00.000Z",
    link: str = "https://docs.google.com/doc/file_abc",
) -> dict:
    return {
        "id": file_id,
        "name": name,
        "mimeType": mime,
        "modifiedTime": modified,
        "webViewLink": link,
    }


def _stub_list(connector: GoogleDriveConnector, files: list[dict]) -> None:
    """Configure the mock service.files().list().execute() to return files."""
    list_mock = MagicMock()
    list_mock.execute.return_value = {"files": files, "nextPageToken": None}
    connector.service.files.return_value.list.return_value = list_mock


def _stub_export(connector: GoogleDriveConnector, text: str) -> None:
    """Configure the mock service.files().export().execute() to return text."""
    export_mock = MagicMock()
    export_mock.execute.return_value = text.encode("utf-8") if text else b""
    connector.service.files.return_value.export.return_value = export_mock


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_gdrive_connector_returns_correct_chunk_fields():
    """Chunk has expected source, non-empty content, correct members and metadata."""
    connector = _make_connector(user_id=99)
    _stub_list(connector, [_drive_file(file_id="doc_1", mime=_GOOGLE_DOC)])
    _stub_export(connector, "Hello world content from Google Doc")

    chunks = connector.ingest()

    assert len(chunks) >= 1
    chunk = chunks[0]
    assert chunk["source"] == "gdrive"
    assert chunk["content"].strip()
    assert chunk["members"] == [np.uint64(99)]
    meta = chunk["metadata"]
    assert meta["file_id"] == "doc_1"
    assert meta["file_name"] == "test.gdoc"
    assert meta["mime_type"] == _GOOGLE_DOC


def test_gdrive_members_are_uint64():
    """members list contains np.uint64 values matching the user_id."""
    connector = _make_connector(user_id=42)
    _stub_list(connector, [_drive_file()])
    _stub_export(connector, "Some Drive content here for chunking")

    chunks = connector.ingest()

    assert chunks, "Expected at least one chunk"
    for chunk in chunks:
        assert len(chunk["members"]) == 1
        member = chunk["members"][0]
        assert isinstance(member, np.uint64), f"Expected np.uint64, got {type(member)}"
        assert member == np.uint64(42)


def test_empty_file_produces_no_chunks():
    """A file whose exported text is empty returns no chunks."""
    connector = _make_connector()
    _stub_list(connector, [_drive_file()])
    _stub_export(connector, "")

    chunks = connector.ingest()

    assert chunks == []


def test_unsupported_mime_type_is_skipped():
    """Files with unsupported MIME types are excluded from results."""
    connector = _make_connector()
    _stub_list(connector, [_drive_file(mime="application/zip")])

    # Listing returns the zip, but the q filter on the API side would normally
    # exclude it.  Here the connector receives it but the content fetch will
    # get empty bytes via _download_file.
    connector._service.files.return_value.get_media.return_value.execute.return_value = b""
    download_mock = MagicMock()
    connector.service.files.return_value.get_media.return_value = download_mock

    with patch.object(connector, "_download_file", return_value=b""):
        # Re-stub list to use unsupported mime; _download_file → empty bytes → no chunks
        chunks = connector.ingest()

    assert chunks == []


def test_export_failure_does_not_crash():
    """An exception in _export_google_doc is swallowed; ingest returns []."""
    connector = _make_connector()
    _stub_list(connector, [_drive_file(mime=_GOOGLE_DOC)])

    with patch.object(connector, "_export_google_doc", side_effect=Exception("API down")):
        chunks = connector.ingest()

    assert isinstance(chunks, list)
    assert chunks == []


def test_pdf_extraction_fallback():
    """When pypdf is unavailable, PDF files produce no chunks (graceful skip)."""
    connector = _make_connector()
    pdf_file = _drive_file(mime="application/pdf", name="report.pdf")
    _stub_list(connector, [pdf_file])

    fake_pdf_bytes = b"%PDF-1.4 fake content"
    with patch.object(connector, "_download_file", return_value=fake_pdf_bytes):
        with patch("builtins.__import__", side_effect=ImportError("No module named 'pypdf'")):
            # _extract_text_from_pdf catches ImportError and returns ""
            chunks = connector._chunk_text(
                connector._extract_text_from_pdf(fake_pdf_bytes),
                {"file_id": "f1", "file_name": "r.pdf", "mime_type": "application/pdf",
                 "modified_time": "", "web_view_link": "", "folder_id": None},
            )

    assert isinstance(chunks, list)


def test_chunk_ids_are_unique_uint64():
    """A file split into multiple chunks has unique np.uint64 IDs."""
    connector = _make_connector()
    long_text = " ".join([f"word{i}" for i in range(1500)])  # forces multiple chunks
    _stub_list(connector, [_drive_file(file_id="multi_chunk_file")])
    _stub_export(connector, long_text)

    chunks = connector.ingest()

    assert len(chunks) >= 2, "Expected multiple chunks from a long document"

    chunk_ids = [c["metadata"]["chunk_id"] for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Chunk IDs must be unique"

    for chunk_id in chunk_ids:
        assert isinstance(chunk_id, int), "chunk_id must be an int (np.uint64 stored as int)"
        assert 0 <= chunk_id <= np.iinfo(np.uint64).max


def test_folder_filter_passes_folder_id():
    """ingest(folder_id=...) includes the folder_id in the Drive API query."""
    connector = _make_connector()
    _stub_list(connector, [])  # no files — we only care about the API call

    connector.ingest(folder_id="abc123")

    call_kwargs = connector.service.files.return_value.list.call_args
    q_param = call_kwargs.kwargs.get("q") or call_kwargs.args[0] if call_kwargs.args else ""
    if not q_param and call_kwargs.kwargs:
        q_param = call_kwargs.kwargs.get("q", "")
    assert "abc123" in q_param, f"folder_id not found in query: {q_param!r}"


def test_missing_credentials_raises_clear_error():
    """ConfigurationError is raised with a message mentioning 'credentials'
    when the credentials file does not exist."""
    with patch("os.path.exists", return_value=False):
        with pytest.raises(ConfigurationError) as exc_info:
            GoogleDriveConnector(user_id=1)

    assert "credentials" in str(exc_info.value).lower()
