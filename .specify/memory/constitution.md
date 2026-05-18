<!--
SYNC IMPACT REPORT
==================
Version change: 1.0.0 → 2.0.0
Bump rationale: MAJOR — all five prior principles were discarded and replaced with ten
  new, backward-incompatible principles reflecting the enterprise AI harness architecture.
  Project identity corrected from PKM app to enterprise-grade AI Second Brain platform.

Modified principles (old → new):
  I.   Frictionless Capture         → I.   Permissions Before Retrieval
  II.  Interconnected Knowledge     → II.  Grounded Over Fluent
  III. Retrieval-First Design       → III. Separation of Generation and Evaluation
  IV.  Open and Portable Formats    → IV.  Hard-Threshold Evaluation
  V.   Simplicity Over Scope        → V.   Bounded Retries
  (new) —                           → VI.  Observability Is First-Class
  (new) —                           → VII. Cost-Aware By Default
  (new) —                           → VIII.Stateless Services, Async Pipelines
  (new) —                           → IX.  Constitution Is Binding
  (new) —                           → X.   Test The Failure Modes

Added sections:
  - Technology Stack (fully specified)

Removed sections: N/A

Templates requiring updates:
  ✅ .specify/memory/constitution.md — this file (written)
  ✅ .specify/templates/plan-template.md — Constitution Check is dynamic; no static update needed
  ✅ .specify/templates/spec-template.md — no constitution-specific constraints to encode
  ✅ .specify/templates/tasks-template.md — no principle-driven task type changes in template
  ✅ .specify/templates/commands/ — directory is empty; no update needed

Deferred TODOs: none — all placeholders resolved.
-->

# Second Brain Constitution

## Core Principles

### I. Permissions Before Retrieval

RBAC filters MUST be applied before any document or chunk reaches the LLM context.
The LLM layer MUST never have direct access to raw storage.
Permission checks MUST be performed at the retrieval layer — not as a post-processing step
on the LLM output. Any code path that bypasses this gate is a security violation and MUST
be rejected at code review.

### II. Grounded Over Fluent

Every claim in a generated response MUST trace to a retrieved chunk via an explicit citation.
A sparse, citation-backed answer MUST be preferred over a fluent, unsupported one.
Responses that cannot be grounded MUST surface a retrieval-failure signal rather than
synthesizing content from model weights alone.

### III. Separation of Generation and Evaluation

The agent that grades a response MUST NOT be the same agent that produced it.
The Evaluator agent MUST be configured to be skeptical: its default posture is to find
grounds for FAIL, not to find grounds for PASS.
No component is permitted to self-certify its own output quality.

### IV. Hard-Threshold Evaluation

The Evaluator MUST issue a binary PASS or FAIL verdict based on explicit numeric thresholds.
Evaluated dimensions include (at minimum): grounding ratio, source coverage, RBAC compliance,
and hallucination score.
Fuzzy or qualitative judgment ("mostly good," "acceptable") is not a valid evaluation outcome.
Threshold values MUST be defined in configuration and version-controlled alongside the code.

### V. Bounded Retries

On an Evaluator FAIL, the Generator receives the Evaluator's critique and is permitted
at most 2 retry loops.
After 2 consecutive FAILs, the pipeline MUST surface the failure — with the critique and
the last response — to the calling layer rather than spin indefinitely.
Silent degradation (returning a FAIL result as if it passed) is prohibited.

### VI. Observability Is First-Class

Every Planner contract, retrieval set, generation round, and evaluation verdict MUST emit a
structured trace event.
Debugging and audit capabilities are non-optional features; they are architectural constraints.
The system MUST support correlation of a full query lifecycle — from ingestion trigger to
final response — via a single trace ID.
Phase 3 target: OpenTelemetry-compatible traces exported to a configurable backend.

### VII. Cost-Aware By Default

The Planner MUST set a per-query token budget before invoking retrieval or generation.
Reranking MUST reduce the candidate set before expensive LLM calls.
Model routing MUST prefer cheaper models first; expensive models are only invoked when
cheaper models fail to satisfy the Planner's contract.
Token consumption MUST be logged per query for cost attribution.

### VIII. Stateless Services, Async Pipelines

All API-layer services MUST be stateless and horizontally scalable.
Ingestion MUST be queue-based and asynchronous; synchronous ingestion paths are prohibited
in production configurations.
No sticky session or in-process state is permitted in the API or retrieval layers.
State lives in the vector DB, keyword index, metadata store, and message queue — not in
application memory.

### IX. Constitution Is Binding

Every new component, service, or agent MUST reference the feature spec and the harness
diagram before implementation begins.
No architectural decision that affects RBAC, retrieval, evaluation, retry logic, or
observability may be improvised; it requires a constitution amendment.
"It seemed reasonable at the time" is not a justification for bypassing a principle.

### X. Test The Failure Modes

Happy-path tests are table stakes, not test coverage.
The test suite MUST include explicit cases for: empty retrieval results, contradicting sources,
RBAC violations (access denied, missing permissions), malformed or adversarial queries,
Evaluator FAIL leading to retry exhaustion, and LLM timeout / provider error.
A new component without failure-mode tests MUST NOT be merged to `main`.

## Technology Stack

- **Backend**: Python 3.11+, FastAPI, Uvicorn
- **Vector DB**: Qdrant (local Docker, collection `second_brain`)
- **Keyword search**: BM25 via `rank-bm25`
- **Retrieval strategy**: Hybrid — BM25 + vector embeddings + metadata filtering
- **Embeddings**: `sentence-transformers`, model `all-MiniLM-L6-v2`
- **LLM access**: OpenRouter API, default model `meta-llama/llama-3.3-70b-instruct:free`,
  via the `openai` Python SDK pointed at the OpenRouter base URL
- **Document parsing**: `unstructured` / `pypdf`
- **Config**: `python-dotenv` + `pydantic-settings`
- **Testing**: `pytest`
- **Dev environment**: Windows 11, VS Code, PowerShell, Python `venv`
- **Deployment**: Docker containers, stateless services, queue-based async ingestion
- **Observability**: Structured JSON logging (current); OpenTelemetry traces (Phase 3)
- **Frontend**: Deferred to Phase 5 — API-first until then

## Development Workflow

All features MUST follow the Spec Kit workflow in order:

1. `/speckit-specify` — Define user stories, acceptance criteria, and requirements
2. `/speckit-clarify` — Resolve ambiguities before design begins
3. `/speckit-plan` — Produce architecture, data model, and API contracts
4. `/speckit-tasks` — Generate dependency-ordered implementation tasks
5. `/speckit-implement` — Execute tasks one at a time, in declared order
6. `/speckit-analyze` — Validate cross-artifact consistency before shipping

Each feature MUST live on its own branch (created by `speckit.git.feature`) and MUST NOT
be merged to `main` until all acceptance scenarios from the spec pass.

Skipping or reordering steps is a constitution violation and MUST be justified in writing
alongside the implementation plan.

## Governance

This constitution supersedes all informal conventions. Any practice that contradicts a
principle here MUST be reconciled before the relevant PR is merged.

**Amendment procedure**:
1. Author proposes a change with written rationale.
2. The change is applied to this file and the version is bumped per the versioning policy below.
3. All affected templates and runtime guidance docs are updated in the same commit.
4. A new Sync Impact Report is prepended to this file as an HTML comment.

**Versioning policy**:
- MAJOR bump: A principle is removed, fundamentally redefined, or made backward-incompatible.
- MINOR bump: A new principle or section is added, or existing guidance is materially expanded.
- PATCH bump: Clarifications, wording improvements, or typo fixes with no semantic change.

**Compliance review**: Every implementation plan MUST include a "Constitution Check" gate
(generated by `/speckit-plan`) that maps each of the ten principles to a pass/fail status
before Phase 0 research begins and again after Phase 1 design is complete.

**Version**: 2.0.0 | **Ratified**: 2026-05-18 | **Last Amended**: 2026-05-18
