# Phase 0 Research: Agentic Harness Loop

**Branch**: `001-agentic-harness-loop` | **Date**: 2026-05-18

All decisions below resolve unknowns identified in the Technical Context and Constitution Check.

---

## Decision 1: LLM Client — openai SDK vs httpx

**Decision**: Migrate Generator (and optionally Evaluator) from raw `httpx` calls to the `openai` Python SDK pointed at the OpenRouter base URL.

**Rationale**: The constitution tech stack mandates "OpenRouter API via the `openai` Python SDK." The current Generator and Evaluator use raw `httpx`, which bypasses the SDK's retry logic, streaming support, and structured error handling. The `openai` SDK accepts a `base_url` parameter that redirects all calls to OpenRouter — no OpenRouter-specific client is needed.

**How to apply**:
```python
from openai import AsyncOpenAI
client = AsyncOpenAI(
    api_key=settings.openrouter_api_key,
    base_url="https://openrouter.ai/api/v1",
)
```

**Alternatives considered**:
- Keep `httpx` — rejected because it violates the constitution tech stack and requires manual retry/timeout logic
- Use `anthropic` SDK — rejected because OpenRouter is the designated gateway and supports the openai-compatible API

---

## Decision 2: Evaluator Threshold Alignment

**Decision**: Replace the current four criteria (grounding 0.7, completeness 0.6, hallucination 0.8, consistency 0.7) with the spec-mandated four criteria, all moved to `settings`:

| Criterion | Type | Threshold | Config Key |
|-----------|------|-----------|------------|
| grounding_ratio | float 0–1 | ≥ 0.8 | `eval_grounding_threshold` |
| source_coverage | int (distinct docs) | ≥ 1 | `eval_source_coverage_min` |
| rbac_compliance | bool | True (strict) | — (boolean, no threshold) |
| hallucination_score | float 0–1 | = 1.0 (zero hallucination) | `eval_hallucination_threshold` |

**Rationale**: FR-004 and constitution Principle IV require exact, config-driven thresholds. "Completeness" and "consistency" from the current evaluator are not in the spec — removing them eliminates ambiguity and aligns the evaluator with the harness contract.

**Alternatives considered**:
- Keep completeness/consistency as auxiliary scores (not gates) — rejected because the spec defines exactly four hard-threshold criteria; additional criteria introduce undocumented evaluation surface
- Hardcode thresholds in the evaluator prompt — rejected because Principle IV requires thresholds to be "defined in configuration and version-controlled alongside the code"

---

## Decision 3: RBAC Compliance at Evaluation Time

**Decision**: The Evaluator checks RBAC compliance by comparing each cited chunk's `source` (and optionally a `scope` field) against the `permitted_scopes` list in the Planner contract. RBAC filtering at retrieval is deferred.

**Rationale**: The spec assumption explicitly excludes retrieval-layer changes. The Evaluator receives the full Planner contract (which includes `permitted_scopes`) and can cross-reference cited chunk sources against it. A cited chunk whose source is not in `permitted_scopes` causes `rbac_compliance = False` and a FAIL verdict.

**Scope metadata note**: Current chunks have a `source` field (document filename). `permitted_scopes` from the Planner is a list of allowed source identifiers. The Evaluator will treat a cited chunk as in-scope if its `source` value appears in `permitted_scopes`, or if `permitted_scopes` is empty (meaning no restriction). This is a string-match approach adequate for Phase 1.

**Alternatives considered**:
- Skip RBAC in Evaluator, rely only on retrieval-layer filtering — rejected because retrieval-layer RBAC is out of scope and leaving no RBAC gate would be a constitution violation
- Add a separate RBAC-check step before the Generator — rejected because this adds a pipeline stage not in the spec and requires retrieval-layer changes

---

## Decision 4: Structured Trace Format

**Decision**: Emit a `trace` list in the Orchestrator response. Each entry is a dict:

```json
{
  "step": "generation | evaluation | retry | outcome",
  "attempt": 1,
  "timestamp": "2026-05-18T10:00:00.000Z",
  "tokens_used": 650,
  "result": "confidence:0.85 | PASS | FAIL | exhausted | passed",
  "critique": ""
}
```

The `trace` list is appended to on every step and included in the final `PipelineResponse`. It is also emitted via `logger.info` as a structured JSON log line at each step.

**Rationale**: Constitution Principle VI requires a structured trace event at every pipeline step. The dict-list format is the simplest structure that satisfies the requirement, integrates naturally with loguru's JSON-mode output, and requires no new dependencies.

**Alternatives considered**:
- OpenTelemetry spans — deferred to Phase 3 per the constitution; adding OTel now is premature
- Separate trace table in a database — overkill for Phase 1; the trace is returned inline and logged; a future observability feature can persist it

---

## Decision 5: Planner Contract Extension

**Decision**: Extend the Planner's JSON output schema with two new fields: `permitted_scopes` and `intent`. Both are included in the system prompt and parsed into the returned dict.

```json
{
  "expanded_query": "...",
  "search_terms": ["..."],
  "success_criteria": "...",
  "token_budget": 800,
  "complexity": "simple|medium|complex",
  "permitted_scopes": [],
  "intent": "..."
}
```

`permitted_scopes` defaults to `[]` (no restriction) when the Planner cannot determine scope from the query. `intent` is a one-sentence normalized restatement of the user's goal — used by the Generator for context.

**Rationale**: The Evaluator needs `permitted_scopes` to perform RBAC compliance checking. The Generator benefits from `intent` for a cleaner context window. Both fields have safe defaults and are backward-compatible with the existing Orchestrator logic.

**Alternatives considered**:
- Hard-code `permitted_scopes = []` in the Orchestrator — rejected because the Planner is the right place to determine access scope from the query context; defaulting in the Orchestrator hides the intent
- Add `permitted_scopes` as a separate API parameter — rejected because it splits the contract across two layers; the Planner contract is the single source of truth

---

## Decision 6: Test Strategy

**Decision**: All three agent tests use `pytest` with `unittest.mock.patch` to mock the LLM client (`AsyncOpenAI.chat.completions.create`). No live API calls in tests. Each test file covers:
- One happy-path case (full PASS flow)
- At least two failure modes (e.g., insufficient context, RBAC violation, grounding fail, retry exhaustion)

**Rationale**: Constitution Principle X requires failure-mode tests. Mocking the LLM allows deterministic, fast, offline tests of all code paths. Live API integration tests are a future concern.

**Test files**:
- `tests/agents/test_generator.py`: happy path, insufficient context (INSUFFICIENT_CONTEXT), token budget exceeded
- `tests/agents/test_evaluator.py`: happy path PASS, grounding threshold fail, RBAC compliance fail
- `tests/agents/test_orchestrator.py`: happy path (PASS on attempt 1), retry-then-pass (FAIL attempt 1, PASS attempt 2), retry exhaustion (FAIL all 3 attempts)

**Alternatives considered**:
- Integration tests against live OpenRouter — rejected for CI because they are flaky, slow, and incur cost; reserved for manual smoke testing
- Test with httpx mock (respx) — rejected because once migrated to openai SDK, mocking the SDK client directly is cleaner
