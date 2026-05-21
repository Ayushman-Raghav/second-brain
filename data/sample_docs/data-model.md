# Data Model: Agentic Harness Loop

Six components (all in-memory Python dicts): **RetrievalContract**, **RankedChunk**, **GeneratorResponse**, **EvaluationVerdict**, **TraceEvent**, **PipelineResponse**. No ORM or database schema changes are required — data flows in-memory through the pipeline.

---

## 1. RetrievalContract (Planner output)

Produced by `run_planner()`. Serves as the binding specification for the entire loop.

```python
{
    "expanded_query":   str,        # rewritten query optimised for retrieval
    "search_terms":     list[str],  # key terms for BM25 boosting
    "success_criteria": str,        # what a complete answer must address
    "token_budget":     int,        # max output tokens per generation call
    "complexity":       str,        # "simple" | "medium" | "complex"
    "permitted_scopes": list[str],  # allowed source identifiers ([] = unrestricted)
    "intent":           str,        # one-sentence normalised restatement of user goal
}
```

**Validation rules**:
- `token_budget` must be > 0; default 800 if Planner omits it
- `permitted_scopes` must be a list; default [] if Planner omits it
- `complexity` must be one of the three enum values; default "medium"

---

## 2. RankedChunk (Retrieval output)

Produced by `hybrid_search()`. One dict per chunk; list ordered by descending RRF score.

```python
{
    "text":         str,    # raw chunk text
    "source":       str,    # source document identifier (e.g. "report_q1.pdf")
    "score":        float,  # per-method relevance score
    "chunk_index":  int,    # position of this chunk within its source document
    "method":       str,    # "bm25" | "vector" | "hybrid"
    "rrf_score":    float,  # reciprocal rank fusion combined score (hybrid only)
}
```

**RBAC note**: `source` is used by the Evaluator to check `permitted_scopes`. No `scope` field is added to chunks in this feature; string-match on `source` against `permitted_scopes` is the Phase 1 approach.

---

## 3. GeneratorResponse (Generator output)

Produced by `run_generator()`. Candidate answer with citations and confidence.

```python
{
    "response":         str,        # answer text; citations inline as [chunk_1], [chunk_2]
    "citations":        list[str],  # e.g. ["chunk_1", "chunk_3"] — chunk indices cited
    "confidence":       float,      # 0.0–1.0; model's self-assessed reliability
    "needs_retrieval":  bool,       # True when generator signals INSUFFICIENT_CONTEXT
    "retrieval_hint":   str,        # search hint if needs_retrieval is True; else ""
}
```

**Validation rules**:
- `response` starting with "INSUFFICIENT_CONTEXT" → `needs_retrieval` must be True
- `citations` entries must match the pattern `chunk_N` where N ≥ 1
- `confidence` must be in [0.0, 1.0]; default 0.0 if absent

---

## 4. EvaluationVerdict (Evaluator output)

Produced by `run_evaluator()`. Binary verdict with per-criterion scores and critique.

```python
{
    "verdict":          str,    # "PASS" | "FAIL"
    "scores": {
        "grounding":        float,  # 0.0–1.0; fraction of claims traced to a chunk
        "source_coverage":  int,    # count of distinct source documents cited
        "rbac_compliance":  bool,   # True iff all cited chunks are in permitted_scopes
        "hallucination":    float,  # 0.0–1.0; 1.0 = zero hallucination
    },
    "critique":         str,    # human-readable explanation of failures; "" on PASS
    "fix_instruction":  str,    # concrete instruction to Generator for retry; "" on PASS
}
```

**Hard thresholds** (from `settings`):
| Criterion | Gate | Config key |
|-----------|------|------------|
| grounding | ≥ `eval_grounding_threshold` (default 0.8) | `eval_grounding_threshold` |
| source_coverage | ≥ `eval_source_coverage_min` (default 1) | `eval_source_coverage_min` |
| rbac_compliance | == True | — |
| hallucination | ≥ `eval_hallucination_threshold` (default 0.5) | `eval_hallucination_threshold` |

A single criterion below its threshold causes `verdict = "FAIL"`.

---

## 5. TraceEvent (per-step observability)

One dict per pipeline step. Appended to the `trace` list in the Orchestrator.

```python
{
    "step":         str,    # "generation" | "evaluation" | "retry" | "outcome"
    "attempt":      int,    # 1-indexed attempt number (retries increment this)
    "timestamp":    str,    # ISO 8601 UTC, e.g. "2026-05-18T10:00:00.000Z"
    "tokens_used":  int,    # output tokens consumed this step (0 for outcome step)
    "result":       str,    # "confidence:<float>" | "PASS" | "FAIL" | "exhausted" | "passed"
    "critique":     str,    # evaluator critique text; "" when not applicable
}
```

---

## 6. PipelineResponse (Orchestrator output / API response body)

Produced by `run_pipeline()`. This is the payload returned by `POST /ask`.

```python
{
    "answer":             str,         # final response text with inline citations
    "citations":          list[str],   # chunk identifiers cited in the final answer
    "confidence":         float,       # generator's self-assessed confidence (last attempt)
    "passed":             bool,        # True iff evaluation verdict is PASS
    "failure_flag":       bool,        # True iff returned after retry exhaustion (FAIL)
    "critique":           str,         # last evaluator critique; "" on PASS
    "source_provenance":  list[str],   # distinct source doc identifiers that contributed chunks
    "plan":               dict,        # RetrievalContract as returned by Planner
    "evaluation": {
        "verdict":    str,             # "PASS" | "FAIL"
        "scores":     dict,            # per-criterion scores (see EvaluationVerdict)
        "critique":   str,             # "" on PASS
    },
    "chunks_used":        int,         # total chunks passed to Generator
    "trace":              list[dict],  # ordered list of TraceEvent dicts
}
```

**Invariants**:
- `passed == True` → `failure_flag == False`, `critique == ""`
- `failure_flag == True` → `passed == False`, `critique != ""`
- Every chunk identifier in `citations` corresponds to a chunk in the retrieval set used
- `source_provenance` is derived by collecting `chunk["source"]` for every cited chunk (de-duplicated)

---

## 7. Config Extensions (app/config.py)

New fields added to `Settings`:

```python
# Vector store
indices_dir: str = "indices"   # directory for main.tvim and payload.json

# Evaluator thresholds (version-controlled)
eval_grounding_threshold:    float = 0.8
eval_source_coverage_min:    int   = 1
eval_hallucination_threshold: float = 1.0

# LLM models (override via .env)
generator_model:  str = "llama-3.3-70b-versatile"
evaluator_model:  str = "llama-3.3-70b-versatile"
planner_model:    str = "llama-3.3-70b-versatile"
```

Model names moved from hardcoded module-level constants to `settings` so they can be overridden via `.env` without code changes.

---

## 8. Vector Store (app/db/turbovec_store.py)

The platform uses **turbovec** as its vector store. It runs entirely in-process — no external service or network connection is required.

**Persistence**: The turbovec index is written to `indices/main.tvim` on every upsert and delete. Chunk payload (text, source, chunk_index, file_type) is written to `indices/payload.json` alongside the index file. Both files are updated atomically via a write-to-tmp-then-replace pattern.

**On startup**: `get_index()` checks for `indices/main.tvim`. If the file exists, it loads the index with `IdMapIndex.load()` and calls `prepare()`, then loads `payload.json` to restore `_payload_store` and `_source_to_ids`. If no file exists, a fresh `IdMapIndex(dim=384, bit_width=4)` is created.

**Module-level state**:

```python
_index:         IdMapIndex | None       # single shared index; lazy-initialised
_payload_store: dict[int, dict]         # chunk_id -> {text, source, chunk_index, file_type}
_source_to_ids: dict[str, set[int]]     # source -> set of chunk IDs
```

**Public API** (no client argument — state is module-level):

| Function | Signature | Description |
|----------|-----------|-------------|
| `upsert_chunks` | `(chunks: list[dict]) -> int` | Add or replace chunks; writes checkpoint |
| `search_vectors` | `(query_vector, top_k, source_filter) -> list[dict]` | ANN search with optional source filter |
| `delete_by_source` | `(source: str) -> None` | Remove all chunks for a source; writes checkpoint |

**Embedding dimensions**: `all-MiniLM-L6-v2` produces 384-dimensional vectors (L2-normalised). `all-mpnet-base-v2` produces 768-dimensional vectors.
