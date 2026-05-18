# Tasks: Agentic Harness Loop

**Input**: Design documents from `specs/001-agentic-harness-loop/`

**Prerequisites**: plan.md ✅ | spec.md ✅ | research.md ✅ | data-model.md ✅ | contracts/ ✅

**Tests**: Included — explicitly required by FR-012 (happy path + ≥ 2 failure modes per component)

**Organization**: Tasks grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story?] Description`

- **[P]**: Can run in parallel (different files, no dependencies on in-progress tasks)
- **[Story]**: Which user story this task belongs to (US1–US5)

## Path Conventions

Single project layout per plan.md:
- Agent code: `app/agents/`
- Config: `app/config.py`
- Tests: `tests/agents/`

---

## Phase 1: Setup

**Purpose**: Test directory structure and SDK verification — no code logic yet

- [ ] T001 Create `tests/__init__.py` and `tests/agents/__init__.py` (empty files to make tests a package)
- [ ] T002 [P] Add `openai` to `requirements.txt` if missing; verify `pip install openai` succeeds in the venv

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Config extensions and Planner contract extension — MUST be complete before any agent changes

**⚠️ CRITICAL**: Generator, Evaluator, and Orchestrator all depend on `settings` fields and the Planner's `permitted_scopes` output

- [ ] T003 Extend `app/config.py`: add `eval_grounding_threshold: float = 0.8`, `eval_source_coverage_min: int = 1`, `eval_hallucination_threshold: float = 1.0`, `generator_model: str = "meta-llama/llama-3.3-70b-instruct:free"`, `evaluator_model: str = "meta-llama/llama-3.3-70b-instruct:free"`, `planner_model: str = "deepseek/deepseek-chat-v3-0324:free"` — per data-model.md Config Extensions section
- [ ] T004 [P] Update `PLANNER_SYSTEM_PROMPT` in `app/agents/planner.py` to include `permitted_scopes` (list of allowed source identifiers, default `[]`) and `intent` (one-sentence query restatement) in the required JSON output schema
- [ ] T005 [P] Update `run_planner` in `app/agents/planner.py`: change `MODEL` constant to use `settings.planner_model`; update `json.loads` parsing to extract `permitted_scopes` (default `[]`) and `intent` (default `""`) with safe fallbacks

**Checkpoint**: `app/config.py` has all threshold and model settings; `run_planner` returns `permitted_scopes` and `intent` in the contract dict

---

## Phase 3: User Story 1 — Grounded Query Response (Priority: P1) 🎯 MVP

**Goal**: Generator produces responses where every claim cites a specific chunk; signals clearly when context is insufficient rather than hallucinating

**Independent Test**: Call `run_generator` with a known set of mock chunks and a plan dict; verify the response JSON contains `citations` referencing chunk indices, and that an empty-chunks call produces a response starting with "INSUFFICIENT_CONTEXT"

### Tests for User Story 1

- [ ] T006 [P] [US1] Add happy-path test in `tests/agents/test_generator.py`: patch `openai.AsyncOpenAI` to return a valid JSON response with `citations: ["chunk_1"]` and `confidence: 0.85`; call `run_generator(query, plan, chunks)`; assert `result["citations"]` is non-empty and `result["confidence"]` is between 0 and 1
- [ ] T007 [P] [US1] Add insufficient-context test in `tests/agents/test_generator.py`: patch `openai.AsyncOpenAI` to return `{"response": "INSUFFICIENT_CONTEXT ...", "citations": [], "confidence": 0.1, "needs_retrieval": true, "retrieval_hint": "search for X"}`; assert `result["needs_retrieval"]` is `True` and `result["retrieval_hint"]` is non-empty
- [ ] T008 [P] [US1] Add token-budget test in `tests/agents/test_generator.py`: capture the `max_tokens` argument passed to `client.chat.completions.create`; assert it equals `plan["token_budget"]`

### Implementation for User Story 1

- [ ] T009 [US1] Replace the `httpx.AsyncClient` LLM call in `app/agents/generator.py` with `openai.AsyncOpenAI(api_key=settings.openrouter_api_key, base_url="https://openrouter.ai/api/v1")`; update `run_generator` to call `client.chat.completions.create(model=settings.generator_model, max_tokens=plan.get("token_budget", 800), messages=[...])`; parse `response.choices[0].message.content`
- [ ] T010 [US1] Update `GENERATOR_SYSTEM_PROMPT` in `app/agents/generator.py`: require that every factual claim includes an inline citation in the form `[chunk_N]`; clarify that `INSUFFICIENT_CONTEXT` must appear as the first word when context is insufficient; keep JSON output schema identical to the existing format
- [ ] T011 [US1] Update `run_generator` in `app/agents/generator.py`: add guard — if `plan.get("token_budget", 800) <= 0`, return an insufficiency response dict immediately without an API call (`{"response": "INSUFFICIENT_CONTEXT: token budget is zero.", "citations": [], "confidence": 0.0, "needs_retrieval": False, "retrieval_hint": ""}`)

**Checkpoint**: `pytest tests/agents/test_generator.py -v` — all 3 tests pass; `run_generator` uses `AsyncOpenAI` and respects `token_budget`

---

## Phase 4: User Story 2 — Automatic Quality Evaluation and Retry (Priority: P1)

**Goal**: Evaluator produces PASS/FAIL verdict with 4-criterion scores; Orchestrator retries on FAIL (up to 2 times) passing critique to Generator; surfaces failure_flag and critique when retries are exhausted

**Independent Test**: Use mocked Generator and Evaluator; run `run_pipeline`; verify that on a FAIL-then-PASS sequence the fix_instruction is in the second generator call's query, and that 3×FAIL produces `failure_flag=True` with a non-empty `critique`

### Tests for User Story 2

- [ ] T012 [P] [US2] Add happy-path test in `tests/agents/test_orchestrator.py`: mock `run_planner`, `hybrid_search`, `run_generator` (returns confidence 0.85), `run_evaluator` (returns `PASS`); call `run_pipeline("query")`; assert `result["passed"]` is `True`, `result["failure_flag"]` is `False`, `result["critique"]` is `""`
- [ ] T013 [P] [US2] Add retry-then-pass test in `tests/agents/test_orchestrator.py`: mock `run_evaluator` to return `FAIL` on call 1 (with `fix_instruction="Add more citations"`) then `PASS` on call 2; assert `run_generator` was called twice and the second call's `query` argument contains the fix_instruction text
- [ ] T014 [P] [US2] Add retry-exhaustion test in `tests/agents/test_orchestrator.py`: mock `run_evaluator` to always return `FAIL` with a critique; call `run_pipeline`; assert `result["failure_flag"]` is `True`, `result["passed"]` is `False`, and `result["critique"]` is non-empty

### Implementation for User Story 2

- [ ] T015 [US2] Replace the `httpx.AsyncClient` LLM call in `app/agents/evaluator.py` with `openai.AsyncOpenAI(api_key=settings.openrouter_api_key, base_url="https://openrouter.ai/api/v1")`; update `run_evaluator` to call `client.chat.completions.create(model=settings.evaluator_model, max_tokens=600, messages=[...])`
- [ ] T016 [US2] Rewrite `EVALUATOR_SYSTEM_PROMPT` in `app/agents/evaluator.py` to assess exactly 4 criteria: `grounding` (0.0–1.0), `source_coverage` (int count of distinct cited source docs), `rbac_compliance` (boolean: True iff all cited chunk sources are in `permitted_scopes`, or `permitted_scopes` is empty), `hallucination` (0.0–1.0, 1.0 = zero hallucination); remove `completeness` and `consistency`; update the required JSON output schema accordingly with `fix_instruction` field
- [ ] T017 [US2] Add RBAC context to `run_evaluator`'s `user_message` in `app/agents/evaluator.py`: include `permitted_scopes = plan.get("permitted_scopes", [])` and the list of cited chunk sources (`generated.get("citations", [])` mapped to `chunk["source"]`) so the LLM can assess compliance; when `permitted_scopes` is empty, instruct the evaluator that RBAC is unrestricted
- [ ] T018 [US2] Update verdict logic in `run_evaluator` in `app/agents/evaluator.py`: after parsing LLM JSON, apply hard threshold gates from `settings` — if `grounding < settings.eval_grounding_threshold` OR `source_coverage < settings.eval_source_coverage_min` OR `rbac_compliance is False` OR `hallucination < settings.eval_hallucination_threshold` then override `verdict` to `"FAIL"`; ensure `critique` and `fix_instruction` are non-empty strings on FAIL
- [ ] T019 [US2] Update `run_pipeline` in `app/agents/orchestrator.py`: remove the `needs_retrieval` re-retrieval branch (lines 32–41 approx); keep the `fix_instruction` critique-passback logic but ensure it appends the FULL evaluator `critique` (not just `fix_instruction`) to the generator query on retry
- [ ] T020 [US2] Add `failure_flag` and `source_provenance` to the return dict in `run_pipeline` in `app/agents/orchestrator.py`: `failure_flag = evaluation["verdict"] == "FAIL"` after loop exit; `source_provenance = list(dict.fromkeys(chunk["source"] for chunk in chunks if f"chunk_{chunks.index(chunk)+1}" in generated.get("citations", [])))` — or simpler: collect cited chunk sources by matching citation indices; add both fields to the returned dict

**Checkpoint**: `pytest tests/agents/test_orchestrator.py -v` — all 3 tests pass; evaluator and orchestrator use `AsyncOpenAI`; `failure_flag` and `source_provenance` present in pipeline response

---

## Phase 5: User Story 3 — Evaluation Completeness (Priority: P2)

**Goal**: Each of the 4 evaluation criteria is independently assessable and independently testable; a single criterion failure produces a clear, specific critique

**Independent Test**: Submit a response that violates exactly one threshold at a time; verify the verdict is `FAIL` and the critique names that specific criterion

### Tests for User Story 3

- [ ] T021 [P] [US3] Add grounding-fail test in `tests/agents/test_evaluator.py`: mock LLM to return `scores.grounding = 0.55` (below 0.8 threshold); call `run_evaluator`; assert `result["verdict"] == "FAIL"` and `"grounding"` appears in `result["critique"]`
- [ ] T022 [P] [US3] Add source-coverage-fail test in `tests/agents/test_evaluator.py`: mock LLM to return `scores.source_coverage = 0` (below min 1); assert `result["verdict"] == "FAIL"`
- [ ] T023 [P] [US3] Add RBAC-fail test in `tests/agents/test_evaluator.py`: mock LLM to return `scores.rbac_compliance = false`; provide a plan with `permitted_scopes = ["allowed.pdf"]` and a generated response citing a chunk from `"restricted.pdf"`; assert `result["verdict"] == "FAIL"` and `"rbac"` or `"scope"` appears in `result["critique"]` (case-insensitive)
- [ ] T024 [P] [US3] Add hallucination-fail test in `tests/agents/test_evaluator.py`: mock LLM to return `scores.hallucination = 0.60` (below threshold 1.0); assert `result["verdict"] == "FAIL"`
- [ ] T025 [P] [US3] Add PASS test in `tests/agents/test_evaluator.py`: mock LLM to return all 4 criteria passing (grounding=0.9, source_coverage=2, rbac_compliance=true, hallucination=1.0); assert `result["verdict"] == "PASS"`, `result["critique"] == ""`, `result["fix_instruction"] == ""`

### Implementation for User Story 3

- [ ] T026 [US3] Verify `run_evaluator` in `app/agents/evaluator.py` returns `fix_instruction` as a separate key alongside `critique` in the parsed result dict; if the LLM omits `fix_instruction`, default to `""` on PASS and a copy of `critique` on FAIL; no new LLM prompt changes needed if T016 already handles this

**Checkpoint**: `pytest tests/agents/test_evaluator.py -v` — all 5 tests pass; each criterion independently triggers FAIL

---

## Phase 6: User Story 5 — Token Budget Compliance (Priority: P2)

**Goal**: Every generation and retry call individually respects the caller-supplied token budget; zero-budget queries return an explicit insufficiency notice without an API call

**Independent Test**: Call `run_generator` with `plan["token_budget"] = 0`; verify no API call is made and the response signals insufficiency. Call `run_pipeline` with a plan containing a low budget; verify every `run_generator` call receives that budget as `max_tokens`

### Tests for User Story 5

- [ ] T027 [P] [US5] Add zero-budget test in `tests/agents/test_generator.py`: call `run_generator(query, {"token_budget": 0}, chunks)` without patching the openai client; assert the result is an insufficiency dict (`needs_retrieval` is `True` or `response` starts with `"INSUFFICIENT_CONTEXT"`) and the openai client was NOT called
- [ ] T028 [P] [US5] Add retry-budget test in `tests/agents/test_orchestrator.py`: mock `run_generator` and capture call args for both attempt 1 and attempt 2; assert both calls receive a plan dict where `token_budget` is unchanged (same value, not decremented or accumulated)

### Implementation for User Story 5

- [ ] T029 [US5] Confirm the zero-budget guard added in T011 in `app/agents/generator.py` is correct and the returned dict sets `needs_retrieval=False` (since the issue is the budget, not missing context); adjust the response message and `needs_retrieval` value to accurately reflect "budget too small" rather than "context insufficient"
- [ ] T030 [US5] Verify in `run_pipeline` in `app/agents/orchestrator.py` that `plan` is passed unchanged to every `run_generator` call across retries — the `token_budget` key must not be mutated between attempts; add a comment documenting this invariant

**Checkpoint**: `pytest tests/agents/test_generator.py tests/agents/test_orchestrator.py -v` — zero-budget and retry-budget tests pass

---

## Phase 7: User Story 4 — Full Trace Auditability (Priority: P3)

**Goal**: Every pipeline step (generation, evaluation, retry decision, final outcome) emits a structured trace event; the full trace list is returned in the API response

**Independent Test**: Run `run_pipeline` with mocked agents; assert `result["trace"]` is a list where the last entry has `step == "outcome"`, and the list contains entries for each generation and evaluation step that occurred

### Tests for User Story 4

- [ ] T031 [P] [US4] Add trace-completeness test in `tests/agents/test_orchestrator.py` (happy path): call `run_pipeline` (1 generation, 1 evaluation); assert `result["trace"]` has exactly 3 entries (generation, evaluation, outcome); assert last entry is `{"step": "outcome", ...}` with `result == "passed"`
- [ ] T032 [P] [US4] Add trace-retry test in `tests/agents/test_orchestrator.py` (retry scenario): mock FAIL on attempt 1, PASS on attempt 2; assert `result["trace"]` contains a `"retry"` step entry with a non-empty `critique` field, and the total trace length is 6 (gen1, eval1, retry, gen2, eval2, outcome)

### Implementation for User Story 4

- [ ] T033 [US4] Add `from datetime import datetime, timezone` and `import json` imports to `app/agents/orchestrator.py`; add `trace: list[dict] = []` initialization at the start of `run_pipeline`
- [ ] T034 [US4] Emit a `generation` TraceEvent in `run_pipeline` after each `run_generator` call: `trace.append({"step": "generation", "attempt": attempt, "timestamp": datetime.now(timezone.utc).isoformat(), "tokens_used": 0, "result": f"confidence:{generated.get('confidence', 0)}", "critique": ""})` — `tokens_used` defaults to 0 until T038 adds openai usage parsing
- [ ] T035 [US4] Emit an `evaluation` TraceEvent in `run_pipeline` after each `run_evaluator` call: `trace.append({"step": "evaluation", "attempt": attempt, "timestamp": datetime.now(timezone.utc).isoformat(), "tokens_used": 0, "result": evaluation["verdict"], "critique": evaluation.get("critique", "")})`
- [ ] T036 [US4] Emit a `retry` TraceEvent in `run_pipeline` before each retry (when `verdict == "FAIL"` and `attempt < MAX_RETRIES + 1`): `trace.append({"step": "retry", "attempt": attempt, "timestamp": datetime.now(timezone.utc).isoformat(), "tokens_used": 0, "result": "retry", "critique": evaluation.get("critique", "")})`
- [ ] T037 [US4] Emit an `outcome` TraceEvent at the end of `run_pipeline` before the return statement: `result = "passed" if evaluation["verdict"] == "PASS" else "exhausted"`; `trace.append({"step": "outcome", "attempt": attempt, "timestamp": ..., "tokens_used": 0, "result": result, "critique": evaluation.get("critique", "") if result == "exhausted" else ""})`
- [ ] T038 [US4] Add `trace` to the returned dict in `run_pipeline`; emit each TraceEvent to the log via `logger.info({"trace_event": event})` for structured log observability

**Checkpoint**: `pytest tests/agents/test_orchestrator.py -v` — trace-completeness and trace-retry tests pass; `result["trace"]` is present in all pipeline responses

---

## Final Phase: Polish & Cross-Cutting Concerns

**Purpose**: End-to-end validation, structured log hygiene, and schema conformance

- [ ] T039 [P] Add structured log lines in `app/agents/orchestrator.py` for each TraceEvent if not already done in T038: use `logger.info` with a dict arg (not f-string) so loguru can emit JSON-mode logs — satisfies constitution Principle VI structured trace requirement
- [ ] T040 Run full test suite `pytest tests/agents/ -v` and fix any remaining failures before marking this task complete
- [ ] T041 [P] Manually call `POST /ask` (with Uvicorn running and Qdrant up) on a query with ingested documents; verify the response body contains `passed`, `failure_flag`, `source_provenance`, and `trace` fields matching `contracts/ask-endpoint.md`
- [ ] T042 [P] Run the verification table in `quickstart.md` manually: happy path, insufficient context, retry exhaustion, trace completeness — confirm each scenario behaves as documented

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1 (Setup)**: No dependencies — start immediately
- **Phase 2 (Foundational)**: Depends on Phase 1 — BLOCKS all agent phases
- **Phase 3 (US1)**: Depends on Phase 2 — can start after config + planner are updated
- **Phase 4 (US2)**: Depends on Phase 2 — can start in parallel with Phase 3 (different files: evaluator.py + orchestrator.py vs generator.py)
- **Phase 5 (US3)**: Depends on Phase 4 — evaluator must be realigned before per-criterion tests make sense
- **Phase 6 (US5)**: Depends on Phase 3 — generator token-budget guard from T011 must exist
- **Phase 7 (US4)**: Depends on Phase 4 — orchestrator structure must be stable before trace emission is added
- **Polish (Final)**: Depends on all phases complete

### User Story Dependencies

- **US1 (P1)**: No dependency on other user stories
- **US2 (P1)**: No dependency on US1 — evaluator and orchestrator are separate files; can proceed in parallel
- **US3 (P2)**: Depends on US2 — evaluator thresholds must be realigned (Phase 4) before per-criterion test coverage
- **US5 (P2)**: Depends on US1 — generator guard (T011) must exist before US5 tests
- **US4 (P3)**: Depends on US2 — orchestrator must be restructured before trace emission tasks

### Within Each Phase

- Write tests before implementation (constitution Principle X)
- Tests within a phase marked [P] can all be written in parallel
- Implementation tasks within a phase that touch the same file are sequential
- Implementation tasks touching different files within a phase are parallel

### Parallel Opportunities

**Phase 2**: T004 and T005 are parallel (both touch planner.py but at different locations — check if same line/function before running concurrently)

**Phase 3 tests**: T006, T007, T008 — all parallel (same test file, different test functions)

**Phase 3 impl**: T009 and T010 touch the same file (generator.py) — sequential; T011 depends on T009

**Phase 4 tests**: T012, T013, T014 — all parallel (same test file, different test functions)

**Phase 4 impl**: T015, T016, T017, T018 all touch evaluator.py — sequential; T019, T020 touch orchestrator.py — can run after evaluator changes are done

**Phase 5 tests**: T021, T022, T023, T024, T025 — all parallel

**Phase 7 impl**: T034, T035, T036, T037 are sequential (each adds a trace.append within the same function); T033 must run first

---

## Parallel Example: User Story 2 (Evaluator + Orchestrator)

```
# Write all 3 orchestrator tests in parallel:
Task T012: happy-path test in tests/agents/test_orchestrator.py
Task T013: retry-then-pass test in tests/agents/test_orchestrator.py
Task T014: retry-exhaustion test in tests/agents/test_orchestrator.py

# Then implement evaluator changes sequentially (same file):
T015 → T016 → T017 → T018 (evaluator.py — sequential)

# Then implement orchestrator changes sequentially (same file):
T019 → T020 (orchestrator.py — sequential, can start while evaluator impl is in review)
```

## Parallel Example: User Story 3 (Evaluator Per-Criterion Tests)

```
# Write all 5 evaluator tests in parallel (different test functions, same file):
Task T021: grounding-fail test
Task T022: source-coverage-fail test
Task T023: RBAC-fail test
Task T024: hallucination-fail test
Task T025: PASS test

# Then run implementation check:
T026: verify fix_instruction field (usually a no-op if T016 was complete)
```

---

## Implementation Strategy

### MVP First (User Story 1 — Generator only)

1. Complete Phase 1: Setup
2. Complete Phase 2: Foundational
3. Complete Phase 3: US1 (Generator migration + tests)
4. **STOP and VALIDATE**: `pytest tests/agents/test_generator.py` passes; `POST /ask` returns cited response
5. Proceed to Phase 4 (US2) for the evaluation layer

### Incremental Delivery

1. **After Phase 3**: Generator is grounded, cited, openai-SDK-based ✓
2. **After Phase 4**: Evaluator is aligned to spec thresholds; retry loop works; `failure_flag` and `source_provenance` in response ✓
3. **After Phase 5**: All 4 evaluator criteria are independently tested ✓
4. **After Phase 6**: Token budget is a hard per-call cap; zero-budget handled gracefully ✓
5. **After Phase 7**: Full structured trace in every response ✓
6. **After Polish**: End-to-end verified against `contracts/ask-endpoint.md` ✓

### Parallel Team Strategy

With two developers after Phase 2:

- **Dev A**: Phase 3 (US1 — generator.py)
- **Dev B**: Phase 4 (US2 — evaluator.py + orchestrator.py)
- Both stories are independent (different source files); merge order doesn't matter

---

## Notes

- `[P]` tasks = different files or different test functions — confirm no same-line edits before parallelising
- Tests MUST be written before implementation tasks within each phase
- Run `pytest tests/agents/ -v` after each phase before starting the next
- The `openai` SDK migration pattern is the same for Generator and Evaluator — reference T009 when implementing T015
- `source_provenance` in T020 relies on citation index matching — test this carefully with the happy-path orchestrator test (T012)
- Trace timestamps use `datetime.now(timezone.utc).isoformat()` — UTC only, never local time
- Avoid mutating `plan` dict between retries — pass by reference but do not modify keys
