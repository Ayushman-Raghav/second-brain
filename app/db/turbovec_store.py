import json
import os
import numpy as np
from turbovec import IdMapIndex
from loguru import logger
from app.config import settings

EMBEDDING_DIMS = {
    "all-MiniLM-L6-v2": 384,
    "all-mpnet-base-v2": 768,
    "BAAI/bge-base-en-v1.5": 768,
}

_index: IdMapIndex | None = None
_payload_store: dict[int, dict] = {}
_source_to_ids: dict[str, set[int]] = {}

_INVALID_ID = np.iinfo(np.uint64).max


def _payload_path() -> str:
    return os.path.join(settings.indices_dir, "payload.json")


def _load_payload() -> None:
    path = _payload_path()
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for k, v in data.get("payload_store", {}).items():
        _payload_store[int(k)] = v
    for src, ids in data.get("source_to_ids", {}).items():
        _source_to_ids[src] = set(ids)
    logger.info(f"Loaded payload store: {len(_payload_store)} entries, {len(_source_to_ids)} sources")


def get_index() -> IdMapIndex:
    global _index
    if _index is not None:
        return _index

    dim = EMBEDDING_DIMS[settings.embedding_model]
    index_path = os.path.join(settings.indices_dir, "main.tvim")

    if os.path.exists(index_path):
        _index = IdMapIndex.load(index_path)
        _index.prepare()
        _load_payload()
        logger.info(f"Loaded index from {index_path}")
    else:
        _index = IdMapIndex(dim=dim, bit_width=4)
        logger.info(f"Created new IdMapIndex dim={dim}")

    return _index


def _checkpoint() -> None:
    os.makedirs(settings.indices_dir, exist_ok=True)

    index_path = os.path.join(settings.indices_dir, "main.tvim")
    tmp_path = index_path + ".tmp"
    get_index().write(tmp_path)
    os.replace(tmp_path, index_path)

    payload_path = _payload_path()
    tmp_payload = payload_path + ".tmp"
    data = {
        "payload_store": {str(k): v for k, v in _payload_store.items()},
        "source_to_ids": {src: list(ids) for src, ids in _source_to_ids.items()},
    }
    with open(tmp_payload, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp_payload, payload_path)

    logger.debug(f"Checkpoint written to {index_path} + payload.json")


def upsert_chunks(chunks: list[dict]) -> int:
    index = get_index()
    ids = np.array([c["id"] for c in chunks], dtype=np.uint64)
    vectors = np.array([c["vector"] for c in chunks], dtype=np.float32)
    for id_ in ids:
        if index.contains(id_):
            index.remove(id_)
    index.add_with_ids(vectors, ids)

    for chunk in chunks:
        cid = int(chunk["id"])
        entry: dict = {
            "text": chunk["text"],
            "source": chunk["source"],
            "chunk_index": chunk["chunk_index"],
            "file_type": chunk["file_type"],
            "source_type": chunk.get("source_type", "document"),
        }
        if chunk.get("ingested_at"):
            entry["ingested_at"] = chunk["ingested_at"]
        for meta_key in ("slack_meta", "notion_meta", "github_meta", "gdrive_meta", "postgres_meta", "bench_meta"):
            if chunk.get(meta_key):
                entry[meta_key] = chunk[meta_key]
        _payload_store[cid] = entry
        _source_to_ids.setdefault(chunk["source"], set()).add(cid)

    _checkpoint()
    return len(chunks)


def search_vectors(
    query_vector: list[float],
    top_k: int = 10,
    source_filter: str | None = None,
    allowlist: set[int] | None = None,
) -> list[dict]:
    index = get_index()
    if len(index) == 0:
        return []

    # Empty allowlist means the caller has no access — short-circuit.
    if allowlist is not None and len(allowlist) == 0:
        return []

    dim = EMBEDDING_DIMS[settings.embedding_model]
    q = np.array(query_vector, dtype=np.float32).reshape(1, dim)

    # Build effective ID set by intersecting source_filter and RBAC allowlist.
    effective_ids: set[int] | None = None
    if source_filter is not None:
        effective_ids = _source_to_ids.get(source_filter, set())
        if allowlist is not None:
            effective_ids = effective_ids & allowlist
    elif allowlist is not None:
        effective_ids = allowlist

    if effective_ids is not None:
        if not effective_ids:
            return []
        effective_k = min(top_k, len(effective_ids))
        ids_arr = np.array(list(effective_ids), dtype=np.uint64)
        scores, ids = index.search(q, k=effective_k, allowlist=ids_arr)
    else:
        scores, ids = index.search(q, k=top_k)

    scores_flat = np.array(scores).flatten()
    ids_flat = np.array(ids).flatten()

    results = []
    for score, id_ in zip(scores_flat, ids_flat):
        if id_ == _INVALID_ID:
            continue
        payload = _payload_store.get(int(id_))
        if payload is None:
            continue
        adjusted_score = float(score)
        if payload.get("source_type") == "authoritative":
            adjusted_score = adjusted_score * settings.authoritative_source_boost
        result: dict = {
            "text": payload["text"],
            "source": payload["source"],
            "score": round(adjusted_score, 4),
            "chunk_index": payload["chunk_index"],
            "source_type": payload.get("source_type", "document"),
        }
        if payload.get("ingested_at"):
            result["ingested_at"] = payload["ingested_at"]
        if payload.get("slack_meta"):
            result["slack_meta"] = payload["slack_meta"]
        results.append(result)

    return results


def delete_by_source(source: str) -> None:
    index = get_index()
    ids = _source_to_ids.pop(source, set())

    for cid in ids:
        index.remove(cid)
        _payload_store.pop(cid, None)

    if ids:
        _checkpoint()

    logger.info(f"Deleted {len(ids)} chunks for source: {source}")
