"""Google Drive connector.

Fetches files from a Drive account (or a specific folder) and returns
them as chunked Chunk objects ready for embedding and turbovec ingestion.

Supported MIME types (configurable via settings):
  - Google Docs  → exported as text/plain
  - Google Slides → exported as text/plain
  - text/plain, text/markdown → downloaded as bytes, decoded UTF-8
  - application/pdf → downloaded, text extracted via pypdf (if installed)

Interface
---------
connector = GoogleDriveConnector(user_id=42)
chunks = connector.ingest(folder_id="optional_folder_id")

Permission model
----------------
members = [user_id] (plain int) — the Drive account owner.
Only that user can retrieve these chunks through the RBAC allowlist.
"""

from __future__ import annotations

import hashlib
import io
from typing import TypedDict, Optional

import numpy as np
from loguru import logger

from app.config import settings

# Guarded imports — connector is optional
try:
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from google_auth_oauthlib.flow import InstalledAppFlow
except ImportError:  # pragma: no cover
    build = None  # type: ignore[assignment]
    MediaIoBaseDownload = None  # type: ignore[assignment]
    Credentials = None  # type: ignore[assignment]
    Request = None  # type: ignore[assignment]
    InstalledAppFlow = None  # type: ignore[assignment]


_GOOGLE_DOC = "application/vnd.google-apps.document"
_GOOGLE_SLIDES = "application/vnd.google-apps.presentation"


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

class ConfigurationError(Exception):
    """Raised when OAuth credentials are missing or invalid."""


class ChunkMetadata(TypedDict):
    file_id: str
    file_name: str
    mime_type: str
    modified_time: str
    web_view_link: str
    folder_id: Optional[str]


class Chunk(TypedDict):
    source: str
    content: str
    members: list
    metadata: ChunkMetadata


# ---------------------------------------------------------------------------
# Connector
# ---------------------------------------------------------------------------

class GoogleDriveConnector:
    """Ingest files from Google Drive into chunked Chunk objects."""

    def __init__(self, user_id: int) -> None:
        if build is None:  # pragma: no cover
            raise RuntimeError(
                "google-api-python-client is not installed. "
                "Run: pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib"
            )
        self.user_id = np.uint64(user_id)
        self._service = None
        self._load_credentials()

    def _load_credentials(self) -> None:
        import os

        credentials_path = settings.gdrive_credentials_path
        token_path = settings.gdrive_token_path
        scopes = settings.gdrive_scopes

        creds = None
        if os.path.exists(token_path):
            creds = Credentials.from_authorized_user_file(token_path, scopes)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not os.path.exists(credentials_path):
                    raise ConfigurationError(
                        f"Google Drive credentials file not found at '{credentials_path}'. "
                        "Download OAuth2 Desktop credentials from Google Cloud Console "
                        "and save as credentials/gdrive_credentials.json. "
                        "See credentials/README.md for full setup instructions."
                    )
                flow = InstalledAppFlow.from_client_secrets_file(credentials_path, scopes)
                creds = flow.run_local_server(port=0)

            os.makedirs(os.path.dirname(token_path) or ".", exist_ok=True)
            with open(token_path, "w", encoding="utf-8") as fh:
                fh.write(creds.to_json())

        self._service = build("drive", "v3", credentials=creds)

    # Lazy service property so tests can inject a mock before the first call
    @property
    def service(self):
        return self._service

    @service.setter
    def service(self, value) -> None:
        self._service = value

    # ------------------------------------------------------------------

    def ingest(self, folder_id: str | None = None) -> list[Chunk]:
        """List Drive files and return all as chunked Chunk objects.

        Args:
            folder_id: Restrict listing to this folder. None = entire Drive.

        Returns:
            List[Chunk] with source="gdrive", content=chunk_text,
            members=[self.user_id], metadata=file attributes.
        """
        supported = settings.gdrive_supported_mime_types
        query_parts = [f"mimeType='{m}'" for m in supported]
        query = "(" + " or ".join(query_parts) + ") and trashed=false"
        if folder_id:
            query += f" and '{folder_id}' in parents"

        all_chunks: list[Chunk] = []
        file_count = 0
        page_token: str | None = None

        while True:
            kwargs: dict = {
                "q": query,
                "pageSize": settings.gdrive_page_size,
                "fields": (
                    "nextPageToken, "
                    "files(id, name, mimeType, modifiedTime, webViewLink)"
                ),
            }
            if page_token:
                kwargs["pageToken"] = page_token

            response = self.service.files().list(**kwargs).execute()
            files = response.get("files", [])

            for file in files:
                mime = file.get("mimeType", "")
                file_id = file.get("id", "")

                try:
                    if mime in (_GOOGLE_DOC, _GOOGLE_SLIDES):
                        text = self._export_google_doc(file_id)
                    elif mime == "application/pdf":
                        raw = self._download_file(file_id)
                        text = self._extract_text_from_pdf(raw)
                    else:
                        raw = self._download_file(file_id)
                        text = raw.decode("utf-8", errors="replace") if raw else ""
                except Exception as exc:
                    logger.warning(f"Google Drive: skipping file_id={file_id}: {exc}")
                    continue

                metadata: ChunkMetadata = {
                    "file_id": file_id,
                    "file_name": file.get("name", ""),
                    "mime_type": mime,
                    "modified_time": file.get("modifiedTime", ""),
                    "web_view_link": file.get("webViewLink", ""),
                    "folder_id": folder_id,
                }

                chunks = self._chunk_text(text, metadata)
                all_chunks.extend(chunks)

            file_count += len(files)
            page_token = response.get("nextPageToken")
            if not page_token:
                break

        logger.info(
            f"Google Drive ingest: {len(all_chunks)} chunks from {file_count} files"
        )
        return all_chunks

    def _export_google_doc(self, file_id: str) -> str:
        # bge-base-en-v1.5 requires query prefix at search time. Document encoding needs no prefix.
        # If changing embedding model, review this prefix.
        try:
            response = self.service.files().export(
                fileId=file_id,
                mimeType="text/plain",
            ).execute()
            if isinstance(response, bytes):
                return response.decode("utf-8", errors="replace")
            return str(response)
        except Exception as exc:
            logger.warning(f"Google Drive: export failed for file_id={file_id}: {exc}")
            return ""

    def _download_file(self, file_id: str) -> bytes:
        try:
            request = self.service.files().get_media(fileId=file_id)
            buf = io.BytesIO()
            downloader = MediaIoBaseDownload(buf, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
            return buf.getvalue()
        except Exception as exc:
            logger.warning(f"Google Drive: download failed for file_id={file_id}: {exc}")
            return b""

    def _extract_text_from_pdf(self, content: bytes) -> str:
        if not content:
            return ""
        try:
            import pypdf  # noqa: PLC0415
            reader = pypdf.PdfReader(io.BytesIO(content))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            logger.debug("pypdf not installed; PDF text extraction skipped")
            return ""
        except Exception as exc:
            logger.warning(f"PDF extraction failed: {exc}")
            return ""

    def _chunk_text(self, text: str, metadata: ChunkMetadata) -> list[Chunk]:
        """Split text into chunks using the same word-based strategy as chunker.py."""
        if not text or not text.strip():
            return []

        chunk_size = settings.chunk_size
        overlap = settings.chunk_overlap
        step = chunk_size - overlap
        file_id = metadata["file_id"]

        words = text.split()
        chunks: list[Chunk] = []
        start = 0
        chunk_index = 0

        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_str = " ".join(words[start:end]).strip()

            if chunk_str:
                # Deterministic uint64 ID: SHA-256 of "file_id:chunk_index", first 8 bytes
                id_bytes = hashlib.sha256(
                    f"{file_id}:{chunk_index}".encode()
                ).digest()[:8]
                chunk_id = np.uint64(int.from_bytes(id_bytes, "big"))

                chunks.append(Chunk(
                    source="gdrive",
                    content=chunk_str,
                    members=[self.user_id],
                    metadata={**metadata, "chunk_index": chunk_index, "chunk_id": int(chunk_id)},
                ))
                chunk_index += 1

            if end >= len(words):
                break
            start += step

        return chunks
