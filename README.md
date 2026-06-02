# Second Brain

Authorization-native retrieval infrastructure for
enterprise AI.

Most RAG systems filter permissions after retrieval.
They search the full corpus, rank the results, then
discard the documents the user isn't allowed to see.
This leaks information through ranking signals and
degrades retrieval quality on the documents that
remain. Second Brain enforces permissions inside the
retrieval kernel itself. Unauthorized documents are
never scored, never ranked, never seen by the LLM.
The security boundary lives in the SIMD search
kernel, not in application middleware.

The system runs a three-agent pipeline — Planner,
Generator, Evaluator — where the Evaluator refuses
to pass any response that isn't directly grounded
in retrieved chunks. When evidence is missing, the
system FAILs loudly rather than hallucinating. The
retrieval layer is hybrid (BM25 + vector) with a graph-aware Planner
that injects codebase structural context into query
expansion. Connectors for Slack, Notion, GitHub,
and Google Drive map their native permission models
directly into the kernel's allowlist.

Built and tested. 213 tests (209 passing; 4 evaluation tests require the optional ragas package) including
adversarial prompt-injection tests that prove the
RBAC kernel ignores query content when enforcing
the allowlist. Citations resolve to real source chunks, and the evaluator refuses to pass any
answer it can't ground in retrieved text — on the current demo corpus it does
exactly that, failing loudly rather than fabricating.

---

## Why This Is Different

Most enterprise RAG systems treat permissions as a post-processing step: retrieve the top candidates from the full corpus, then discard the ones the user isn't allowed to see. This approach has two structural problems that don't go away with better filtering logic.

First, the ranking happened on unauthorized documents. A user in department A should not have their results influenced by the relative scoring of department B's private roadmap — even if those documents are ultimately discarded. Ranking signals can leak information. The metadata of "you ranked highly but were filtered" is itself a signal.

Second, removing top-ranked documents after the fact degrades retrieval quality. If the most semantically similar chunks were unauthorized, the results the user actually sees are the leftovers from a different retrieval problem than the one that was solved.

Second Brain solves this at the architecture level, not the application level. The RBAC allowlist is passed directly into the turbovec search kernel — a Rust library that enforces permissions inside its SIMD search loop. Unauthorized documents are never scored, never ranked, and never visible to any part of the pipeline. The permission boundary sits at the retrieval engine, not above it.

This is the difference between filtering and enforcement. Filtering operates on results. Enforcement operates on the search space.

---

## What It Does

- **Authorization-native hybrid retrieval** — BM25 + turbovec (768-dim BAAI/bge-base-en-v1.5), with RBAC enforced inside the turbovec kernel
- **Three-agent pipeline** — Planner (query expansion, complexity routing), Generator (grounded response, streaming), Evaluator (hallucination check, retry loop with 3-attempt ceiling)
- **Streaming responses** — SSE endpoint delivers tokens as they generate; evaluator runs post-stream so clients aren't blocked
- **Async ingestion queue** — POST returns a job ID immediately; single worker serializes all turbovec writes (enforcing the single-writer constraint)
- **Four connectors** — Slack, Notion, GitHub, Google Drive — each mapping access control to turbovec `allowlist` entries at ingestion time
- **Rate limiting** — 20 req/min on `/ask`, 10 req/min on `/ingest`, via slowapi
- **Health + readiness endpoints** — liveness at `GET /health`, component checks (turbovec, embedder, queue, Groq key) at `GET /health/ready`
- **Evaluation benchmarks** — faithfulness, hallucination rate, citation correctness, recall, latency

---

## Architecture

```
User Query
    │
    ▼
[RBAC Resolver]
  · Resolves user memberships from Slack/Notion/GitHub/Drive
  · Produces uint64 allowlist for turbovec
    │
    ▼
[PLANNER AGENT]
  · Expands query, writes retrieval contract
  · Sets complexity class → model router selects LLM tier
  · Sets token budget
    │
    ▼
[HYBRID RETRIEVAL]
  · BM25 (exact match, rare terms, identifiers)
  · turbovec SIMD search — RBAC allowlist enforced inside kernel
  · Results satisfy the planner's contract or trigger re-retrieval
    │
    ▼
[GENERATOR AGENT]
  · Builds grounded response against the planner's contract
  · Streams tokens via SSE
  · Flags uncertainty; requests re-retrieval if context is insufficient
    │
    ▼
[EVALUATOR AGENT]
  · Checks grounding, hallucination, source coverage, RBAC compliance
  · PASS → return to client
  · FAIL → critique fed back to generator (max 3 attempts)
    │
    ▼
Response — citations, confidence score, source provenance
```

### Core components

| Component | Technology | Notes |
|---|---|---|
| Vector store | turbovec 0.5.1 (Rust + SIMD) | In-process, no separate service, RBAC in kernel |
| Keyword search | BM25 (rank-bm25) | Exact match, identifiers, rare terms |
| Embeddings | BAAI/bge-base-en-v1.5 | 768-dim, bge query prefix at search time |
| LLM — generation | Cerebras (llama3.1-8b) | Fast inference, configurable via .env |
| LLM — evaluation | Groq (llama-3.3-70b-versatile) | Reliable evaluation |
| API | FastAPI 0.115 | Async, streaming, OpenAPI docs at /docs |
| Rate limiting | slowapi | Per-IP, configurable via .env |

---

## Benchmark Results

The evaluation harness (app/evaluation/) scores faithfulness, hallucination
rate, citation correctness, recall, and latency per query. Aggregate scores are
not published yet: on the current sample corpus most queries fail the grounding
check — the evaluator working as designed, not a result worth headlining.
Reproducible aggregate benchmarks are pending a clean-corpus run; raw per-query
output lives in benchmark_raw.json.

---

## Connectors

Each connector maps the source system's access control model to turbovec `allowlist` entries at ingestion time. A user's allowlist is the union of all system memberships resolved by the RBAC layer.

| Connector | Access model | RBAC mapping |
|---|---|---|
| **Slack** | Channel membership | `slack_channel_id → uint64 member IDs` |
| **Notion** | Page and workspace access | `notion_page_id → uint64 member IDs` |
| **GitHub** | Repository access (public/private) | `github:repo → uint64 member IDs` |
| **Google Drive** | File ACL via OAuth2 | `gdrive_file_id → uint64 owner ID` |

All connectors return `List[Chunk]` with `source`, `content`, `members`, and `metadata`. The `members` field is what populates the turbovec allowlist — a connector that omits it silently breaks RBAC for every document it ingests.

Adding a connector means implementing `ingest() → List[Chunk]` and registering it in `job_queue.py`. The RBAC logic lives in turbovec, not in connectors.

---

## Conversation Intelligence

A feature of second-brain that turns a conversation into structured, verifiable output. A transcript (or an audio file) goes in, and three things come out: the action items, the objections raised, and a drafted follow-up. It runs on the existing second-brain stack rather than as a separate service — the conversation flows through the same connector → chunker → embedder → vector-store path as any other document, so it becomes searchable, and the extraction reuses the existing generator/evaluator agent loop.

### Grounded by design

Every action item and objection carries a `source_quote`: a verbatim slice of the transcript, 15 words or fewer. A separate validation step checks that each quote actually appears in the source and rejects anything that doesn't, retrying once before flagging the result as ungrounded. The point is that nothing in the output is unverifiable — every extracted claim traces back to the exact words that produced it.

```json
{
  "grounded": true,
  "action_items": [
    { "text": "Send pricing tiers and competitor comparison by Thursday",
      "owner": "Rep", "source_quote": "I'll get that over by Thursday" }
  ],
  "objections": [
    { "text": "Price is too high", "source_quote": "the price is steep for us right now" },
    { "text": "Already using a competitor", "source_quote": "we already use a competitor" }
  ],
  "follow_up_draft": "..."
}
```

```bash
curl -X POST http://localhost:8000/api/v1/conversations/analyze \
  -H "Content-Type: application/json" \
  -d '{"transcript": "Rep: Can you send pricing? Customer: I'\''ll get that over by Thursday."}'
```

### Local by default, frontier when it earns it

The LLM engine is a config switch, not a code change. It defaults to a local or OpenAI-compatible model (Ollama / Groq); a single `.env` value routes it to a frontier model instead (`CONVERSATION_BASE_URL=anthropic`). That switch surfaced a real finding.

### A capability boundary worth knowing about

The hard part of the extraction wasn't building it — it was one domain nuance. An action item should anchor its quote to the *commitment* ("I'll get that over by Thursday"), not the *request* ("Can you send pricing"). The committing speaker is who you follow up with.

A local Llama 3.3 70B inferred the right owner but kept anchoring the quote to the request, across three prompt revisions — a plain rule, a one-shot example, then a contrastive example showing the wrong case explicitly. It understood *who* should act; it wouldn't quote the right line.

The same prompt, unchanged, run against Claude Sonnet 4.6, anchored to the commitment on the first attempt — and produced a follow-up that referenced the promised date directly. The only variable was the model.

The takeaway isn't "use the big model." It's that this specific reasoning step sits above the local model's ceiling and below the frontier model's floor — so the right architecture is tiered: run the bulk locally, escalate the extraction step where the quality actually matters. Which is the "local-first, cloud when necessary" principle the rest of the system is built on, now with a measured boundary behind it instead of a guess.

### Design notes

- Reuses the existing connector, ingestion, and agent-loop modules — no new vector store or engine.
- Engine selection handles both OpenAI-compatible endpoints (Groq, Ollama) and Anthropic's native SDK, since the auth schemes differ.
- Test suite is hermetic: the extractor tests mock both client branches, so they're deterministic regardless of which engine `.env` points at.

---

## Quick Start

Requires Python 3.10+ and a Groq API key ([free tier](https://console.groq.com): 100K tokens/day).

```bash
# Clone and set up
git clone <repo-url> && cd second-brain
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

Copy `env.example` to `.env` and set your API key:

```env
GROQ_API_KEY=your_groq_key_here
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
EMBEDDING_DIM=768
```

Start the server:

```bash
uvicorn app.main:app --reload
```

Ingest the sample documents:

```bash
curl -X POST http://localhost:8000/api/v1/ingest/directory
```

Verify everything is healthy:

```bash
curl http://localhost:8000/health/ready
# {"status":"ready","checks":{"turbovec":"ok","embedder":"ok","ingestion_queue":"ok","groq":"ok"}}
```

Ask a question:

```bash
curl -X POST http://localhost:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What connectors are supported and how does RBAC work for each?"}'
```

Or stream the response:

```bash
curl -N "http://localhost:8000/api/v1/ask/stream?query=What+is+the+evaluator+retry+ceiling"
```

---

## Security Model

The RBAC allowlist is a `numpy.uint64` array passed as a parameter to `index.search()`. The turbovec kernel only scores vectors whose associated member IDs intersect the allowlist — all others are skipped in the SIMD loop, not filtered afterward. This means the scoring function never executes on unauthorized documents. There is no "rank first, check later" phase.

Member IDs are `uint64` specifically because turbovec's SIMD kernel requires it. Any other dtype is silently rejected or causes a crash (this is documented as a non-negotiable constraint in `CLAUDE.md`). The enforced dtype is what closes the gap between "we filter permissions" and "the engine cannot produce unauthorized results."

The retrieval regression tests include an adversarial case: a prompt injection in the query text designed to trick the pipeline into returning documents outside the allowlist. The test verifies that the allowlist holds regardless of query content — because the allowlist enforcement happens in the kernel, not in query processing.

---

## Test Suite

213 tests (209 passing; 4 require the optional ragas package). Run with:

```bash
pytest tests/ -v
```

Coverage includes:

- **Permission leakage simulation** — users cannot retrieve documents outside their allowlist under any query
- **Adversarial retrieval** — prompt injection in query text cannot bypass RBAC
- **Recall regression** — semantic and exact-match retrieval quality does not degrade
- **Index integrity** — atomic checkpoint pattern verified (write to `.tmp`, then `os.replace`); simulated crash during write does not corrupt the live index
- **Async ingestion** — job queue, retry logic, single-writer enforcement, queue capacity
- **Rate limiting** — 429 returned correctly at threshold; `/health` is never rate-limited
- **Health checks** — liveness latency under 100ms; readiness correctly returns 503 when a component is unavailable

---

## Roadmap

### Complete

- Authorization-native hybrid retrieval (turbovec + BM25)
- Three-agent pipeline (Planner → Generator → Evaluator) with retry loop
- Streaming responses (SSE) alongside blocking endpoint
- All four connectors (Slack, Notion, GitHub, Google Drive)
- Async ingestion pipeline (asyncio.Queue, single worker, exponential backoff)
- RBAC resolver with membership caching
- Model router (complexity-based tier selection)
- Evaluation benchmarks (faithfulness, hallucination, citation, latency)
- Observability dashboard
- Knowledge decay, promotion pipeline, memory guardrails
- Rate limiting (slowapi)
- Health and readiness endpoints

### Planned

- Multi-tenant isolation (separate index namespaces per tenant)
- Production secret management (Vault, AWS Secrets Manager)
- Distributed orchestration (multiple workers with a queue broker)

---

Authorization-native retrieval is the architectural property that makes this useful in enterprise settings. Everything else in the system — the agents, the connectors, the streaming, the benchmarks — exists to make that property production-ready.

---

## License

MIT
