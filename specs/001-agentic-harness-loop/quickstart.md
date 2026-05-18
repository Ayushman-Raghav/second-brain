# Quickstart: Agentic Harness Loop

**Branch**: `001-agentic-harness-loop` | **Date**: 2026-05-18

---

## Prerequisites

- Python 3.11+ virtual environment activated
- `.env` file with `OPENROUTER_API_KEY` set
- Qdrant running locally on port 6333 (or via Docker)

```powershell
# Start Qdrant (Docker)
docker run -p 6333:6333 qdrant/qdrant
```

---

## Running the API

```powershell
uvicorn app.main:app --reload
```

---

## Exercising the Full Pipeline

```powershell
# Ingest some documents first
curl -X POST http://localhost:8000/ingest/directory

# Send a query through the full harness loop
curl -X POST http://localhost:8000/ask `
  -H "Content-Type: application/json" `
  -d '{"query": "What is the data retention policy?"}'
```

**Expected response shape** (PASS):
```json
{
  "answer": "...",
  "citations": ["chunk_1"],
  "confidence": 0.85,
  "passed": true,
  "failure_flag": false,
  "source_provenance": ["document.pdf"],
  "trace": [ ... ]
}
```

---

## Running the Tests

```powershell
# All agent tests (no live API calls required)
pytest tests/agents/ -v

# Individual component
pytest tests/agents/test_generator.py -v
pytest tests/agents/test_evaluator.py -v
pytest tests/agents/test_orchestrator.py -v
```

**Tests mock the LLM client** — no `OPENROUTER_API_KEY` is needed.

---

## Key Configuration (`.env`)

```env
OPENROUTER_API_KEY=sk-or-...

# Evaluator thresholds (override defaults)
EVAL_GROUNDING_THRESHOLD=0.8
EVAL_SOURCE_COVERAGE_MIN=1
EVAL_HALLUCINATION_THRESHOLD=1.0

# Model selection (override defaults)
GENERATOR_MODEL=meta-llama/llama-3.3-70b-instruct:free
EVALUATOR_MODEL=meta-llama/llama-3.3-70b-instruct:free
PLANNER_MODEL=deepseek/deepseek-chat-v3-0324:free
```

---

## Verifying Harness Behaviour

| Scenario | How to trigger | Expected outcome |
|----------|----------------|-----------------|
| Happy path | Ingest docs, query on their content | `passed: true`, citations in answer |
| Insufficient context | Query on a topic with no ingested docs | `answer` starts with INSUFFICIENT_CONTEXT notice; `confidence` low |
| Retry exhaustion | Ingest docs with RBAC-restricted scopes, query with empty `permitted_scopes` | `failure_flag: true`, `critique` explains RBAC failure |
| Trace completeness | Any query | `trace` array has one entry per pipeline step, last entry is `"outcome"` |
