from loguru import logger
from app.config import settings


def chunk_text(text: str, source: str) -> list[dict]:
    words = text.split()
    if not words:
        return []

    chunk_size = settings.chunk_size
    overlap = settings.chunk_overlap
    step = chunk_size - overlap

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_str = " ".join(chunk_words).strip()

        if chunk_str:
            chunks.append({
                "text": chunk_str,
                "source": source,
                "chunk_index": len(chunks),
                "source_type": "authoritative",
            })

        if end == len(words):
            break
        start += step

    logger.debug(f"Chunked '{source}' into {len(chunks)} chunks")
    return chunks