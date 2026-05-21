# Vector Store: turbovec

The platform uses **turbovec** as its vector store. It runs in-process — no external service or port is required.

## Storage

Chunks are stored in two files inside the `indices/` directory:

- `indices/main.tvim` — the turbovec `IdMapIndex` (binary vector index, 384-dimensional `all-MiniLM-L6-v2` embeddings)
- `indices/payload.json` — chunk metadata: `text`, `source`, `chunk_index`, `file_type` for every stored chunk

Both files are written atomically (write to `.tmp` then `os.replace`) on every upsert and delete. There is no Qdrant, no external vector service, and no collection to configure.

## Module-level state (app/db/turbovec_store.py)

```python
_index:         IdMapIndex | None        # single in-process index; lazy-init on first call
_payload_store: dict[int, dict]          # chunk_id (int) -> {text, source, chunk_index, file_type}
_source_to_ids: dict[str, set[int]]      # source name -> set of chunk IDs belonging to that source
```

## Public API

| Function | Signature | Behaviour |
|---|---|---|
| `upsert_chunks` | `(chunks: list[dict]) -> int` | Remove existing IDs if present, add new vectors, write checkpoint |
| `search_vectors` | `(query_vector, top_k, source_filter) -> list[dict]` | ANN search; optional `source_filter` uses allowlist |
| `delete_by_source` | `(source: str) -> None` | Remove all chunk IDs for that source, write checkpoint |

## Startup behaviour

On the first call to `get_index()`:

1. If `indices/main.tvim` exists: load with `IdMapIndex.load(path)`, call `prepare()`, then load `payload.json` to restore `_payload_store` and `_source_to_ids`.
2. If the file does not exist: create `IdMapIndex(dim=384, bit_width=4)` in memory.

The `Settings` field `indices_dir` (default `"indices"`, overridable via `INDICES_DIR` in `.env`) controls where both files are written.
