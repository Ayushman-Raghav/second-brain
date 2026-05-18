from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from pathlib import Path
import shutil
import tempfile
from loguru import logger

from app.config import settings
from app.db.qdrant_store import get_client, upsert_chunks, delete_by_source, init_collection
from app.ingestion.file_connector import extract_text, stable_chunk_id, scan_directory
from app.ingestion.chunker import chunk_text
from app.ingestion.embedder import embed_texts
from app.retrieval.searcher import hybrid_search, update_bm25_corpus, clear_bm25_corpus
from app.agents.orchestrator import run_pipeline

router = APIRouter()


# ── Models ────────────────────────────────────────────────────────────────────

class IngestDirRequest(BaseModel):
    directory: str | None = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    use_bm25: bool = True


class AskRequest(BaseModel):
    query: str


# ── Helpers ───────────────────────────────────────────────────────────────────

def _ingest_file(path: Path, client, source_name: str | None = None) -> dict:
    source = source_name or path.name
    text = extract_text(path)
    if not text:
        return {"source": source, "chunks_stored": 0, "status": "skipped - no text"}

    chunks = chunk_text(text, source)
    if not chunks:
        return {"source": source, "chunks_stored": 0, "status": "skipped - empty chunks"}

    vectors = embed_texts([c["text"] for c in chunks])

    for i, chunk in enumerate(chunks):
        chunk["id"] = stable_chunk_id(source, chunk["chunk_index"])
        chunk["vector"] = vectors[i]
        chunk["file_type"] = path.suffix.lower().lstrip(".")

    delete_by_source(client, source)
    stored = upsert_chunks(client, chunks)
    update_bm25_corpus([
        {"text": c["text"], "source": source, "chunk_index": c["chunk_index"]}
        for c in chunks
    ])

    logger.info(f"Ingested '{source}': {stored} chunks")
    return {"source": source, "chunks_stored": stored, "status": "ok"}


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/ingest/file", tags=["Ingestion"])
async def ingest_uploaded_file(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)
    try:
        client = get_client()
        return _ingest_file(tmp_path, client, source_name=file.filename)
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/ingest/directory", tags=["Ingestion"])
async def ingest_directory(body: IngestDirRequest = IngestDirRequest()):
    directory = body.directory or settings.data_dir
    files = scan_directory(directory)
    if not files:
        raise HTTPException(status_code=404, detail=f"No supported files found in {directory}")
    client = get_client()
    return [_ingest_file(path, client) for path in files]


@router.post("/search", tags=["Retrieval"])
async def search(body: SearchRequest):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    client = get_client()
    results = hybrid_search(
        qdrant_client=client,
        query=body.query,
        top_k=body.top_k,
        use_bm25=body.use_bm25,
    )
    return {"query": body.query, "results": results, "total": len(results)}


@router.post("/ask", tags=["Agents"])
async def ask(body: AskRequest):
    """
    Full agent pipeline: Planner → Retrieval → Generator → Evaluator
    Returns grounded answer with citations, confidence and evaluation scores.
    """
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    result = await run_pipeline(body.query)
    return result


@router.get("/health", tags=["System"])
async def health():
    try:
        client = get_client()
        collections = [c.name for c in client.get_collections().collections]
        return {"status": "ok", "qdrant": "connected", "collections": collections}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Qdrant unavailable: {e}")


@router.delete("/collection/reset", tags=["System"])
async def reset_collection():
    client = get_client()
    client.delete_collection(settings.qdrant_collection)
    init_collection(client)
    clear_bm25_corpus()
    return {"status": "reset complete", "collection": settings.qdrant_collection}