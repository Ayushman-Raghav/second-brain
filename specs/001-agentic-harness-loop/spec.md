# Feature Specification: Agentic Harness Loop

**Feature Branch**: `001-agentic-harness-loop`

**Created**: 2026-05-18

**Status**: Draft

**Input**: User description: "Feature: Agentic Harness Loop — Generator, Evaluator, and Orchestrator. The platform already has a working Planner agent that produces a structured retrieval contract, hybrid retrieval, and a reranker. Build the three missing components: Generator, Evaluator, and Orchestrator."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Grounded Query Response (Priority: P1)

A developer sends a question to the platform's query endpoint. The system produces a response where every claim is linked to a specific source chunk from the document store. The response includes inline citations so the developer can trace each statement back to its source.

**Why this priority**: This is the core value proposition of the platform — providing trustworthy, verifiable answers grounded in retrieved evidence. Without citations traceable to specific source chunks, the platform cannot be used in enterprise contexts where accuracy and auditability are mandatory.

**Independent Test**: Can be fully tested by submitting a query with a known document set and verifying that every factual claim in the response has an inline citation pointing to an actual retrieved chunk.

**Acceptance Scenarios**:

1. **Given** a query is submitted with a set of relevant retrieved chunks, **When** the generator produces a response, **Then** every factual claim in the response references at least one specific source chunk by its identifier.
2. **Given** a query is submitted and the retrieved chunks do not contain enough information to answer it, **When** the generator evaluates the available evidence, **Then** the response explicitly states that available sources are insufficient rather than producing unsupported claims.
3. **Given** a generated response passes all quality thresholds, **When** the loop completes, **Then** the caller receives the response with inline citations and full source provenance (which documents contributed).

---

### User Story 2 - Automatic Quality Evaluation and Retry (Priority: P1)

After a response is generated, the system automatically checks it against four quality thresholds: grounding ratio, source coverage, RBAC compliance, and absence of hallucinations. If the response fails, the system retries generation up to twice, using the evaluator's critique as guidance for improvement.

**Why this priority**: Without automated evaluation and retry, unverified responses reach callers — defeating the purpose of a grounded AI platform. The retry loop is what separates a best-effort chatbot from a quality-assured enterprise answer engine.

**Independent Test**: Can be fully tested by deliberately constructing a query whose first-pass response fails a grounding threshold, then verifying the system retries and that the critique is passed back to the generator.

**Acceptance Scenarios**:

1. **Given** a generated response fails one or more quality thresholds and retry count is below 2, **When** evaluation completes, **Then** the system passes the evaluator's full critique back to the generator and requests a corrected response.
2. **Given** a generated response passes all four quality thresholds, **When** evaluation completes, **Then** the system returns the response immediately without further retries.
3. **Given** a generated response fails evaluation after 2 retries, **When** the retry limit is reached, **Then** the system returns the last response with an explicit failure flag and the critique explaining what thresholds were not met.

---

### User Story 3 - Evaluation Completeness (Priority: P2)

The evaluation step independently assesses four criteria and produces a per-criterion verdict with a detailed critique — entirely separate from the generation step.

**Why this priority**: Per-criterion scoring lets downstream consumers understand precisely what failed and why, enabling targeted debugging, trust calibration, and compliance reporting.

**Independent Test**: Can be fully tested by submitting a response known to fail exactly one threshold and verifying the verdict correctly identifies only that criterion as failing.

**Acceptance Scenarios**:

1. **Given** a generated response is submitted for evaluation, **When** grounding is assessed, **Then** the verdict includes a grounding ratio score and a PASS/FAIL for that criterion (threshold: at least 80% of claims grounded to a specific chunk).
2. **Given** a generated response is submitted for evaluation, **When** source coverage is assessed, **Then** the verdict indicates whether at least one distinct source document was cited.
3. **Given** a generated response is submitted for evaluation, **When** RBAC compliance is assessed, **Then** the verdict is a strict boolean — PASS only if every cited chunk falls within the permitted access scopes.
4. **Given** a generated response is submitted for evaluation, **When** hallucination detection is assessed, **Then** the verdict fails if any claim in the response cannot be traced to text present in at least one retrieved chunk.

---

### User Story 4 - Full Trace Auditability (Priority: P3)

Every step of the processing loop — generation, evaluation, retry decisions, and final outcome — is captured as a structured trace entry. The trace is accessible to callers and operations teams for audit and debugging.

**Why this priority**: Structured traces are required for enterprise compliance, cost attribution, and debugging. Without them, failures are opaque and accountability cannot be established.

**Independent Test**: Can be fully tested by submitting a query and verifying that the trace contains a complete, ordered entry for every loop step with defined fields.

**Acceptance Scenarios**:

1. **Given** any query is processed through the full loop, **When** the loop completes (pass or fail), **Then** a structured trace is available containing an entry for every step: initial generation, each evaluation verdict, each retry, and the final outcome.
2. **Given** the loop completes with at least one retry, **When** the trace is inspected, **Then** each retry entry includes the critique that triggered it and the response produced by that retry.
3. **Given** the loop fails after exhausting retries, **When** the trace is inspected, **Then** the final entry records the failure flag, the last evaluation verdict, and the critique.

---

### User Story 5 - Token Budget Compliance (Priority: P2)

The loop operates within a caller-specified token budget. Every generation and retry call respects this budget, and the trace records token consumption at each step.

**Why this priority**: Token budget enforcement is a core cost-control requirement for enterprise deployments. Unbounded token consumption across retries is financially unacceptable and must be a hard constraint, not a suggestion.

**Independent Test**: Can be fully tested by setting a strict token budget and verifying that neither the initial generation nor any retry exceeds it.

**Acceptance Scenarios**:

1. **Given** a query is submitted with a token budget, **When** the generator produces its response, **Then** the response does not exceed the specified token budget.
2. **Given** a retry is triggered, **When** the retry generation occurs, **Then** the retry also individually respects the same token budget.
3. **Given** the token budget is too small to produce a meaningful response, **When** generation is attempted, **Then** the system returns an explicit insufficiency notice rather than exceeding the budget.

---

### Edge Cases

- What happens when retrieved chunks are empty or contain no usable content?
- What happens when RBAC scope metadata is missing from a retrieved chunk?
- What happens when the evaluator produces a malformed or incomplete verdict?
- What happens when the token budget is too small to produce any response, even the insufficiency notice?
- What happens if the same evaluation threshold fails across all retries?
- How are concurrent queries handled to prevent trace entries from mixing between requests?

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST generate a response that grounds every factual claim to a specific retrieved source chunk, identified by chunk identifier.
- **FR-002**: The system MUST explicitly state when retrieved chunks are insufficient to answer the query, rather than producing unsupported claims.
- **FR-003**: The system MUST include a confidence score with every generated response indicating overall reliability of the answer.
- **FR-004**: The system MUST evaluate every generated response against four hard thresholds before returning it to the caller: grounding ratio (≥ 80% of claims grounded), source coverage (≥ 1 distinct source document cited), RBAC compliance (strict boolean — zero out-of-scope sources), and zero hallucinations.
- **FR-005**: The evaluation step MUST be a logically separate operation from the generation step — it MUST NOT reuse the same underlying call or share intermediate state with generation.
- **FR-006**: When a response fails evaluation and the retry count is below 2, the system MUST pass the evaluator's full per-criterion critique back to the generator and request a corrected response.
- **FR-007**: When evaluation fails after 2 retries, the system MUST surface an explicit failure flag and the evaluator's critique in the response returned to the caller.
- **FR-008**: When evaluation passes, the system MUST return the response with inline citations and source provenance (the set of source documents that contributed cited chunks).
- **FR-009**: The system MUST emit a structured trace entry at every loop step: initial generation, each evaluation verdict, each retry attempt, and the final outcome.
- **FR-010**: The system MUST respect the caller-supplied token budget for every generation and retry call individually.
- **FR-011**: The full loop MUST replace the existing placeholder response call in the query API endpoint, with no change to the endpoint's external interface.
- **FR-012**: Each of the three components (generator, evaluator, orchestrator) MUST have automated tests covering the happy path and at least two distinct failure modes each.

### Key Entities

- **Retrieval Contract**: The structured output of the Planner containing the query intent, permitted access scopes, success criteria, and token budget. Serves as the binding specification for the entire loop.
- **Ranked Chunks**: Retrieved and reranked document excerpts, each with a chunk identifier, source document reference, and RBAC scope metadata.
- **Generated Response**: A candidate answer containing the response text, inline citations (each mapped to a specific chunk identifier), and a confidence score.
- **Evaluation Verdict**: A structured result containing an overall PASS/FAIL decision, per-criterion scores and thresholds, and a detailed critique for any failing criteria.
- **Loop Trace**: An ordered, structured log of every action taken during one loop execution, including inputs, outputs, verdicts, token usage, and retry decisions.
- **Source Provenance**: The set of source documents (by identifier) that contributed cited chunks to the final response, returned alongside a passing response.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Every response returned with a PASS verdict contains at least one inline citation, and every citation is traceable to a specific retrieved chunk used in that query — verified by automated test with 100% coverage of PASS responses.
- **SC-002**: When evaluation fails after 2 retries, the caller response includes a non-empty critique and an explicit failure flag — verified by automated test covering 100% of failure-after-retry cases.
- **SC-003**: The structured trace for any completed query contains an ordered entry for every loop step with no missing steps — verified by automated test across happy path and retry scenarios.
- **SC-004**: No generation or retry call exceeds the caller-supplied token budget — verified by automated test on tight-budget scenarios.
- **SC-005**: The evaluator correctly identifies each of the four threshold types independently: grounding ratio failures, source coverage failures, RBAC violations, and hallucinations — each verified by at least one dedicated failure-mode test.
- **SC-006**: Each of the three components passes automated tests covering the happy path and at least two distinct failure modes.

## Assumptions

- The Planner agent is already operational and produces a valid retrieval contract before the loop begins; this feature does not modify the Planner.
- Hybrid retrieval and reranking are already operational and provide ranked chunks as input to the generator; this feature does not modify retrieval or reranking logic.
- RBAC scope metadata is present on every retrieved chunk; the evaluator can enforce scope compliance by comparing chunk metadata against the permitted scopes in the retrieval contract.
- The token budget in the retrieval contract is measured in output tokens; both generation and retry calls are individually bounded by this value.
- A "hallucination" is operationally defined as any claim in the response that cannot be mapped to text present in at least one of the retrieved chunks used in that query.
- Retries are bounded at 2 additional attempts (3 total generation calls maximum per query).
- The existing query API endpoint has an identified placeholder call that the orchestrator will replace; no changes to the external API contract are in scope.
- Evaluation and generation are separate calls; the evaluator must not share state with or be part of the generator call.
- Concurrent queries are isolated from each other — trace entries from one query do not appear in another query's trace.
