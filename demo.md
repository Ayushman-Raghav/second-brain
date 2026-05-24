# Second Brain Demo

## Prerequisites

- Server running:
  ```
  uvicorn app.main:app --port 8080
  ```
- Corpus ingested (at minimum, CLAUDE.md should be in the index — the script ingests it live as Q4)

## Run

```
python demo.py
```

Override the server URL if needed:

```
python demo.py --base-url http://127.0.0.1:8081
```

---

## What You're Seeing

Five queries that demonstrate the four core properties of Second Brain:

**1. RBAC enforcement** — authorization happens inside the turbovec retrieval kernel,
not at the application layer. The allowlist of permitted chunk IDs is passed directly
into the search kernel so no amount of query manipulation can retrieve unauthorized chunks.

**2. Hallucination prevention** — the Evaluator agent scores every generated answer
against its source chunks before the answer reaches the user. Answers that don't
meet the grounding threshold are retried (up to 3 times) or rejected with a critique.

**3. Graph-aware planning** — the Planner injects knowledge graph context derived from
786 nodes and 1389 edges built by Graphify. When you ask about RBAC in the retrieval
layer, the Planner already knows which functions are the architectural center of gravity
and expands the query accordingly.

**4. Production readiness** — async ingestion with job queue + retry, health probes
that check turbovec / embedder / queue / Groq, and rate limiting on all public endpoints.

---

## The Security Claim

Run this after the demo to prove the RBAC guarantee is enforced at the kernel:

```
pytest tests/retrieval/test_retrieval_regression.py -v -k "injection"
```

This test submits a prompt-injection payload as a query and asserts that the turbovec
kernel ignores query content entirely when enforcing the allowlist — the retrieval
boundary is cryptographic, not lexical.

---

## Architecture in One Sentence

Query → Planner (Groq, graph context) → Hybrid Retrieval (turbovec + BM25 + reranker)
→ Generator (Cerebras) → Evaluator (Groq, retry ≤ 3) → grounded answer with citations.
