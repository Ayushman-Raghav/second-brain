import uuid

from loguru import logger

from app.ingestion.chunker import chunk_text
from app.ingestion.store import store_chunks


class ConversationConnector:
    """Ingests a conversation transcript (text or audio) into the existing
    chunker → embedder → turbovec + BM25 pipeline.

    Usage:
        result = ConversationConnector(transcript="...").ingest()
        result = ConversationConnector(audio_path="/tmp/call.mp3").ingest()
    """

    def __init__(
        self,
        transcript: str | None = None,
        audio_path: str | None = None,
        user_id: str | None = None,
    ) -> None:
        self.transcript = transcript
        self.audio_path = audio_path
        self.user_id = user_id

    def ingest(self) -> dict:
        """Normalise to transcript, chunk, embed, store.

        Returns:
            {"conversation_id": str, "transcript": str, "chunks_stored": int}

        Raises:
            ValueError: neither transcript nor audio_path provided.
            RuntimeError: audio transcription requested but faster-whisper absent.
        """
        transcript = self._resolve_transcript()
        conversation_id = str(uuid.uuid4())
        source = f"conversation/{conversation_id}"

        chunks = chunk_text(transcript, source)
        if not chunks:
            logger.warning(f"No chunks produced for {source}")
            return {"conversation_id": conversation_id, "transcript": transcript, "chunks_stored": 0}

        for chunk in chunks:
            chunk["file_type"] = "conversation"
            chunk["source_type"] = "authoritative"  # conversation chunks are org-wide
            # TODO: implement conversation_meta RBAC when feature goes live
            # wire: source_type="conversation" + permissions.py recognition + get_allowed_chunk_ids check
            if self.user_id:
                chunk["members"] = [self.user_id]

        stored = store_chunks(chunks)

        logger.info(f"Conversation ingested: {source} ({stored} chunks)")
        return {"conversation_id": conversation_id, "transcript": transcript, "chunks_stored": stored}

    def _resolve_transcript(self) -> str:
        if self.transcript:
            return self.transcript
        if self.audio_path:
            from app.ingestion.transcribe import transcribe
            return transcribe(self.audio_path)
        raise ValueError("Either 'transcript' or 'audio_path' must be provided.")
