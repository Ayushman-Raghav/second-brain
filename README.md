# Second Brain AI Platform

An enterprise-grade AI knowledge platform that ingests documents from internal tools (Slack, Notion, Drive, Git), indexes them using hybrid search, and answers queries using a three-agent RAG pipeline with strict permission enforcement.

---

## Architecture

```
User Query
    │
    ▼
[Auth Service]  — RBAC + SSO
    │
    ▼
[Planner Agent]  — expands query, writes retrieval contract, sets token budget
    │
    ▼
[Hybrid Retrieval]  — BM25 + turbovec vector search (RBAC inside kernel)
    │
    ▼
[Reranker]
    │
    ▼
[Generator Agent]  — grounded response, self-flags uncertainty
    │
    ▼
[Evaluator Agent]  — checks grounding, hallucination, completeness → PASS or FAIL
    │
  FAIL ──► back to Generator with critique
    │
  PASS
    │
    ▼
UI  — citations, confidence score, source provenance
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI + Uvicorn |
| Agents | Groq (llama-3.3-70b-versatile) |
| Vector search | turbovec (Rust, SIMD, 4-bit compression) |
| Keyword search | BM25 (rank-bm25) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Ingestion | Slack connector (Notion coming next) |
| Logging | Loguru |
| Tests | Pytest (18/18 passing) |

---

## Getting Started

### 1. Clone and install

```bash
git clone https://github.com/your-username/second-brain.git
cd second-brain
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Mac/Linux
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Open `.env` and fill in your `GROQ_API_KEY`. Get a free key at [console.groq.com](https://console.groq.com).

### 3. Run the API

```bash
uvicorn app.main:app --reload
```

### 4. Test a query

Using Thunder Client (VS Code) or any HTTP client:

```
POST http://127.0.0.1:8000/api/v1/ask
Content-Type: application/json

{
  "query": "what is this document about?"
}
```

---

## Running Tests

```bash
pytest
```

All 18 tests should pass.

---

## Project Structure

```
second-brain/
├── app/
│   ├── agents/
│   │   ├── planner.py       # Expands query into retrieval plan
│   │   ├── generator.py     # Builds grounded response
│   │   └── evaluator.py     # Validates response quality
│   ├── retrieval/
│   │   ├── vector.py        # turbovec search with RBAC
│   │   └── bm25.py          # Keyword search
│   ├── ingestion/           # Connectors (Slack, ...)
│   ├── config.py
│   └── main.py
├── tests/
├── .env.example
├── requirements.txt
├── CLAUDE.md                # Non-obvious constraints for AI-assisted dev
└── README.md
```

---

## Roadmap

- [x] Planner → Generator → Evaluator agentic pipeline
- [x] Hybrid retrieval (BM25 + turbovec)
- [x] RBAC enforced inside vector search kernel
- [x] Slack connector
- [ ] Notion connector
- [ ] Model router (cost optimisation)
- [ ] Observability + full pipeline traces
- [ ] Enterprise hardening (SSO, audit logs)
- [ ] Agent workflows + automation

---

## Key Design Decisions

**turbovec over Qdrant** — RBAC is enforced inside the SIMD search kernel. Documents outside a user's permission set are never scored, never surfaced, and never seen by the LLM. With Qdrant this required post-retrieval filtering, which is both slower and less secure.

**Three-agent harness** — Based on Anthropic's Harness Design pattern. The Evaluator agent provides hard-threshold quality gates (grounding, hallucination, completeness) with a feedback loop back to the Generator on FAIL. This pushes response quality well above single-pass generation.

**Groq for inference** — Low latency, generous free tier (100K tokens/day), and strong support for llama-3.3-70b which handles structured JSON output reliably.
