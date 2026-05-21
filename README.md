# Second Brain AI Platform

> **Retrieval infrastructure with RBAC enforced inside the search kernel — not after it.**

Most enterprise AI systems retrieve broadly and filter permissions afterward. Second Brain enforces authorization *during* retrieval, at the SIMD level. Unauthorized documents are never ranked, never scored, never seen by the pipeline.

---

## Why This Architecture Is Different

### The Problem With Standard Enterprise RAG

```
Standard approach:
  retrieve top-k globally → filter by permissions afterward → discard unauthorized results

Problems:
  - Ranking degrades when top results are removed
  - Wasted compute scoring documents the user can never see
  - Leakage risk from metadata and ranking inference
  - Retrieval quality collapses as permissions get more granular
```

### The Second Brain Approach (turbovec)

```
Second Brain approach:
  RBAC-aware SIMD search → only authorized documents enter the ranking pipeline

Result:
  - Ranking quality preserved under any permission constraint
  - Zero leakage risk — unauthorized docs never enter the pipeline
  - Scales efficiently as organizational hierarchies grow more complex
  - Retrieval integrity holds regardless of permission granularity
```

This is a **systems-engineering decision**, not an application-layer feature. It moves the project closer to search engine infrastructure than to a standard RAG wrapper.

---

## What It Does

Second Brain is an enterprise-grade AI knowledge platform. It ingests organizational knowledge from Slack, Notion, Google Drive, and Git, then makes it queryable through a grounded, cited, permission-aware AI interface.

**The core promise:** employees get accurate, sourced answers from their organization's own knowledge — and only from the parts they're authorized to access.

---

## Architecture

```
User Query
    │
    ▼
[Auth Service] ──── RBAC + SSO
    │
    ▼
[PLANNER AGENT]
  · Expands query into structured retrieval plan
  · Writes success criteria contract
  · Sets token budget and complexity class
    │
    ▼
[Hybrid Retrieval] ──── BM25 + turbovec (RBAC inside SIMD kernel) + Metadata Filter
    │
    ▼
[Reranker]
    │
    ▼
[GENERATOR AGENT]
  · Builds grounded response against the planner's contract
  · Self-flags uncertainty
  · Requests re-retrieval if chunks are insufficient
    │
    ▼
[EVALUATOR AGENT] ◄──── Calibrated thresholds per criterion
  · Checks grounding, RBAC compliance, completeness, hallucination
  · Issues PASS or FAIL + detailed critique
    │
  FAIL ──► Back to Generator with critique (max 3 attempts)
    │
  PASS
    │
    ▼
[Response Cache + Observability]
    │
    ▼
UI — with citations, confidence score, source provenance
```

### Key Components

| Component | Technology | Purpose |
|---|---|---|
| Vector Store | **turbovec** (Rust + SIMD) | Permission-aware semantic search |
| Keyword Search | BM25 | Exact match, rare terms, identifiers |
| LLM Agents | Groq `llama-3.3-70b-versatile` | Planner, Generator, Evaluator |
| Embeddings | `all-MiniLM-L6-v2` | 384-dim sentence embeddings |
| API Layer | FastAPI | Async REST endpoints |
| Observability | Trace logging + dashboard | Full pipeline visibility |

---

## turbovec — The Core Technical Differentiator

turbovec is a Rust vector search library with Python bindings that enforces RBAC directly inside the SIMD search kernel.

### Key Properties

- **4-bit quantization** — 8x memory compression vs float32 (384-dim vectors: ~1.5 KB → ~192 bytes)
- **In-process search** — no separate service, no network hop, no infrastructure to manage
- **RBAC via `allowlist=`** — permission enforcement inside the retrieval engine, not outside it
- **Single `.tvim` file** — entire index persists to one file with atomic checkpoints

### Critical Constraints (read before touching retrieval code)

```python
# IDs MUST be uint64 — turbovec rejects any other type
index.add(vectors, ids=np.array([1, 2, 3], dtype=np.uint64))

# Single writer — concurrent writes will corrupt the index
# Always use the atomic checkpoint pattern:
index.save("/path/to/index.tvim.tmp")
os.replace("/path/to/index.tvim.tmp", "/path/to/index.tvim")

# RBAC allowlist — pass member IDs at search time, not at index time
results = index.search(query_vec, top_k=10, allowlist=user_member_ids)
```

---

## Project Structure

```
second-brain/
├── app/
│   ├── agents/
│   │   ├── planner.py          # Query expansion + retrieval contract
│   │   ├── generator.py        # Grounded response generation
│   │   └── evaluator.py        # Grounding + hallucination checks
│   ├── retrieval/
│   │   ├── turbovec_store.py   # RBAC-aware vector search
│   │   ├── bm25_index.py       # Keyword search layer
│   │   └── reranker.py         # Cross-encoder reranking
│   ├── ingestion/
│   │   ├── slack_connector.py  # Slack messages + threads
│   │   └── notion_connector.py # Notion pages + databases
│   ├── auth/
│   │   └── permissions.py      # RBAC resolver + membership cache
│   ├── orchestration/
│   │   └── orchestrator.py     # Pipeline coordinator
│   ├── observability/
│   │   └── dashboard.py        # Trace logging + metrics
│   ├── config.py               # Settings from .env
│   └── main.py                 # FastAPI app + routes
├── data/
│   └── sample_docs/            # Local ingestion sources
├── tests/                      # 18 passing tests
├── CLAUDE.md                   # Non-obvious constraints for AI-assisted development
├── .env                        # Configuration (see below)
└── requirements.txt
```

---

## Setup

### Prerequisites

- Python 3.10+
- Windows / macOS / Linux
- Groq API key (free tier: 100K tokens/day)

### Install

```bash
# Clone and enter project
cd second-brain

# Create and activate virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Configure `.env`

```env
# Vector store
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=second_brain
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=512
CHUNK_OVERLAP=64

# LLM (Groq)
GROQ_API_KEY=your_groq_key_here
PLANNER_MODEL=llama-3.3-70b-versatile
GENERATOR_MODEL=llama-3.3-70b-versatile
EVALUATOR_MODEL=llama-3.3-70b-versatile

# Evaluator thresholds
EVAL_GROUNDING_THRESHOLD=0.6
EVAL_HALLUCINATION_THRESHOLD=0.6

# App
APP_NAME=Second Brain
DEBUG=true
DATA_DIR=./data/sample_docs
```

### Run

```bash
uvicorn app.main:app --reload
```

Server starts at `http://127.0.0.1:8000`

---

## API

### Ask a question

```http
POST /api/v1/ask
Content-Type: application/json

{
  "query": "What was the decision made about the authentication system in Q3?"
}
```

**Response:**
```json
{
  "answer": "The team decided to adopt OAuth 2.0 with PKCE...",
  "citations": ["slack://engineering/2024-09-12", "notion://decisions/auth-q3"],
  "confidence": 0.87,
  "attempts": 1,
  "passed": true,
  "plan": {
    "expanded_query": "...",
    "complexity": "medium",
    "token_budget": 800
  }
}
```

### Ingest documents

```http
POST /api/v1/ingest
```

### Observability dashboard

```http
GET /api/v1/dashboard
```

---

## Connectors

### Slack

Ingests messages and threads. Permission model maps Slack workspace membership to turbovec `allowlist` entries — users only retrieve messages from channels they're members of.

### Notion

Ingests pages and databases. Permissions resolved from Notion page membership at ingestion time.

### Adding a new connector

1. Create `app/ingestion/your_connector.py`
2. Implement `ingest()` → returns `List[Chunk]` with `source`, `content`, `members`, `metadata`
3. Register in `orchestrator.py`

The connector pattern is intentionally minimal. The RBAC logic lives in turbovec, not in connectors.

---

## Testing

```bash
pytest tests/ -v
```

18 tests covering:
- `uint64` dtype contract enforcement
- Cross-source RBAC isolation (users cannot retrieve across permission boundaries)
- Empty index behaviour
- Evaluator threshold contracts
- Atomic checkpoint pattern

---

## Roadmap

| Phase | Status | Description |
|---|---|---|
| Ingestion + Hybrid Retrieval | ✅ Complete | turbovec + BM25 + embeddings |
| Multi-Agent Pipeline | ✅ Complete | Planner → Generator → Evaluator |
| Connectors | ✅ Partial | Slack ✅, Notion ✅, Drive ❌, Git ❌ |
| Observability | ✅ Complete | Trace logging + dashboard |
| Model Router | 🔲 Next | Route by complexity to cut token cost 60–70% |
| Memory Guardrails | 🔲 Planned | Prevent generated answers from polluting source knowledge |
| Evaluation Benchmarks | 🔲 Planned | Retrieval recall, citation correctness, faithfulness |
| Streaming Responses | 🔲 Planned | Reduce perceived latency |
| Production Hardening | 🔲 Future | Async pipeline, distributed orchestration, multi-tenant isolation |

---

## Current Limitations

- **Token quota:** Groq free tier is 100K tokens/day. Three-agent pipeline uses ~3K tokens per query, giving ~33 queries/day before hitting the limit. The Model Router (next build) will reduce this by 60–70%.
- **Single writer:** turbovec does not support concurrent writes. The ingestion pipeline must be run sequentially or behind a queue.
- **Prototype-grade:** The system is production-oriented but not yet production-ready. Missing: distributed orchestration, streaming, advanced tenant isolation, mature evaluation infrastructure.

---

## Design Decisions

**Why turbovec over Qdrant?**
Qdrant requires a separate service and enforces permissions post-retrieval. turbovec runs in-process and enforces RBAC inside the SIMD kernel. For a single-tenant deployment with complex permission hierarchies, turbovec is architecturally superior.

**Why Groq over OpenAI/Anthropic?**
Free tier with fast inference (llama-3.3-70b-versatile). The model router (upcoming) will make the LLM provider swappable per task complexity.

**Why three agents instead of one?**
The evaluator retry loop catches hallucinations and insufficient grounding that a single-pass generator misses. The cost is latency and tokens; the benefit is answer trustworthiness. For enterprise knowledge systems, trustworthiness is the product.

---

## CLAUDE.md

See `CLAUDE.md` for non-obvious constraints that apply during AI-assisted development — including the `uint64` requirement, the single-writer rule, the atomic checkpoint pattern, and the retry ceiling in the evaluator loop.

---

## License

MIT
