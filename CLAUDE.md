# CLAUDE.md — Second Brain AI Platform

## Read This Before Touching Any Code

This file contains non-negotiable constraints discovered
during development. Violating them causes silent data 
corruption or runaway token costs — not loud errors.

---

## turbovec Constraints (CRITICAL)

### 1. IDs must be uint64 — no exceptions
    ids=np.array([...], dtype=np.uint64)
    Any other dtype is silently rejected or causes a crash.
    This applies everywhere: ingestion, search, updates.

### 2. Single-writer rule
    turbovec does not support concurrent writes.
    All ingestion must be sequential or queue-serialized.
    Never call index.add() from two coroutines simultaneously.

### 3. Atomic checkpoint pattern — always use this
    index.save("index.tvim.tmp")
    os.replace("index.tvim.tmp", "index.tvim")
    Never write directly to the live .tvim file.
    A crash mid-write will corrupt the entire index.

### 4. RBAC allowlist is passed at search time, not index time
    results = index.search(query_vec, top_k=10, 
                           allowlist=user_member_ids)
    Do not filter results after retrieval — pass allowlist
    into the kernel. Post-retrieval filtering defeats the
    entire security model.

### 5. Do NOT modify turbovec_store.py
    Without reading the dtype contract at the top of the 
    file first. Every function in that file has assumptions
    that are not obvious from the signatures.

---

## Evaluator Constraints (CRITICAL)

### 6. Retry ceiling is 3 — never remove it
    The evaluator retries on FAIL up to 3 times.
    This ceiling is non-negotiable.
    Removing it causes silent infinite loops that exhaust
    the entire Groq daily token quota (100K tokens) on 
    a single query.

### 7. Evaluator thresholds are in .env
    EVAL_GROUNDING_THRESHOLD=0.8
    EVAL_HALLUCINATION_THRESHOLD=1.0
    Note: hallucination is a safety scale, not a risk scale —
    1.0 = zero hallucination detected (fully safe), 0.0 = heavily
    hallucinated. The threshold requires a perfect self-scored 1.0
    to pass; there is no partial credit. This is intentional
    strictness, not a placeholder — see tests/agents/test_evaluator.py
    for the designed pass/fail examples.
    Do not hardcode these. Do not lower them without
    running a benchmark run first — lowering thresholds
    accepts answers with detected hallucination.

---

## Agent Architecture Constraints

### 8. Streaming is additive — never replace blocking variants
    run_generator_stream() exists alongside run_generator()
    run_streaming_pipeline() exists alongside run_pipeline()
    The blocking variants are used by the test suite and
    by non-streaming clients. Do not modify or remove them.

### 9. Orchestrator is the only wiring point
    Generator never calls Evaluator directly.
    Planner never calls Generator directly.
    All cross-agent calls route through orchestrator.py.
    This is enforced by design — maintain it.

---

## Model Router

### 10. Three-tier routing
    simple  → openai/gpt-oss-20b   (Groq, LLM_SMALL_MODEL)
    medium  → qwen/qwen3.8-27b     (Groq, LLM_MID_MODEL)
    complex → openai/gpt-oss-120b  (Groq, LLM_LARGE_MODEL)
    Planner / Evaluator → openai/gpt-oss-20b (PLANNER_MODEL, EVALUATOR_MODEL)
    Planner outputs complexity field — router reads it.
    Do not route simple queries to openai/gpt-oss-120b — token quota
    will be exhausted in ~33 queries on free tier.

---

## Ingestion Constraints

### 11. Connector interface contract
    Every connector must return List[Chunk] with fields:
    source, content, members, metadata
    The members field populates the turbovec allowlist.
    A connector that omits members breaks RBAC silently.

### 12. Chunk size is set in .env
    CHUNK_SIZE=512
    CHUNK_OVERLAP=64
    Do not hardcode. Changing these requires re-ingestion
    of the entire corpus — document this when changing.

---

## Test Suite

### 13. 211 passed / 4 failed (ragas-only, ragas package not installed)
    HF_HUB_OFFLINE=1 pytest tests/ -v
    # HF_HUB_OFFLINE=1 prevents an indefinite hang on HuggingFace metadata checks in tests/api/test_health.py even when the embedding model is fully cached locally.
    Required packages: PyGithub, slack-sdk
    If either is missing: pip install PyGithub slack-sdk
    Never commit with failing tests.

### 14. Do not modify test files to make tests pass
    If a test is failing, fix the implementation.
    Tests define the contract — they are not obstacles.

---

## What Is Built (complete)
- Planner Agent (planner.py)
- Generator Agent (generator.py) — blocking + streaming
- Evaluator Agent (evaluator.py) — PASS/FAIL + critique loop
- Orchestrator (orchestrator.py) — run_pipeline + run_streaming_pipeline
- turbovec vector store (turbovec_store.py)
- Embedding: BAAI/bge-base-en-v1.5 (768-dim, bge query prefix applied at search time)
- Model Router (model_router.py)
- Memory Guardrails (guardrails.py)
- Composite Confidence Scoring
- Evaluation Benchmarks (benchmarks.py)
- Observability Dashboard (dashboard.html)
- Slack connector (slack.py)
- Notion connector (notion.py)
- GitHub connector (github_connector.py)
- Google Drive connector (gdrive_connector.py) — OAuth2, Docs/Slides/PDF/txt, uint64 RBAC members
- Async ingestion pipeline (job_queue.py) — asyncio.Queue, single worker, retry + backoff, POST /ingest
- Rate limiting (slowapi) — 20/min on /ask, 10/min on /ingest, no limit on /health
- Health checks — GET /health (liveness, <5ms), GET /health/ready (turbovec + embedder + queue + groq)
- Auth / RBAC resolver (permissions.py)
- SSE streaming endpoint (GET /api/v1/ask/stream)
- Blocking endpoint (POST /api/v1/ask)
- RAGAS integration (ragas_evaluator.py) — POST /api/v1/ragas/evaluate (5/min), GET /api/v1/ragas/benchmark (1/hour)
- Graphify graph context (graph_context.py) — injects knowledge graph nodes into Planner prompt; 786 nodes, 1389 edges; graceful degradation when graph files absent

## What Is NOT Built Yet
- Production hardening (multi-tenant, secret management)

## Known Limitations
- ragas package not installed; ragas_enabled=True in
  config produces 4 failing tests in
  tests/evaluation/test_ragas_evaluator.py
- conversation_base_url is empty; conversation
  intelligence requires local Ollama with qwen3:8b
  pulled to function
- GitHub connector excluded from RBAC benchmark
  (documented limitation)
- Cerebras free quota exhausted as of 2026-09-11;
  LLM_BASE_URL temporarily rerouted to Groq;
  restore when Cerebras billing is resolved
- BM25 corpus persists to {indices_dir}/bm25_corpus.json
  (loaded at startup). update_bm25_corpus() replaces all
  entries for each incoming source — pass every chunk of a
  source in one call, or earlier chunks are dropped
