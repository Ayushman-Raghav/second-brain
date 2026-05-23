from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from loguru import logger
from app.config import settings

EMBEDDING_DIMS = {
    "all-MiniLM-L6-v2": 384,
    "all-mpnet-base-v2": 768,
    "BAAI/bge-base-en-v1.5": 768,
}


def get_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


def init_collection(client: QdrantClient) -> None:
    dim = EMBEDDING_DIMS.get(settings.embedding_model, 768)
    existing = [c.name for c in client.get_collections().collections]

    if settings.qdrant_collection not in existing:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        logger.info(f"Created collection '{settings.qdrant_collection}'")
    else:
        logger.info(f"Collection '{settings.qdrant_collection}' already exists")


def upsert_chunks(client: QdrantClient, chunks: list[dict]) -> int:
    points = [
        PointStruct(
            id=chunk["id"],
            vector=chunk["vector"],
            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
                "file_type": chunk["file_type"],
            },
        )
        for chunk in chunks
    ]
    client.upsert(collection_name=settings.qdrant_collection, points=points)
    return len(points)


def search_vectors(
    client: QdrantClient,
    query_vector: list[float],
    top_k: int = 10,
    source_filter: str | None = None,
) -> list[dict]:
    query_filter = None
    if source_filter:
        query_filter = Filter(
            must=[FieldCondition(key="source", match=MatchValue(value=source_filter))]
        )

    results = client.search(
        collection_name=settings.qdrant_collection,
        query_vector=query_vector,
        limit=top_k,
        query_filter=query_filter,
        with_payload=True,
    )

    return [
        {
            "text": r.payload["text"],
            "source": r.payload["source"],
            "score": round(r.score, 4),
            "chunk_index": r.payload["chunk_index"],
        }
        for r in results
    ]


def delete_by_source(client: QdrantClient, source: str) -> None:
    client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=Filter(
            must=[FieldCondition(key="source", match=MatchValue(value=source))]
        ),
    )
    logger.info(f"Deleted chunks for source: {source}")