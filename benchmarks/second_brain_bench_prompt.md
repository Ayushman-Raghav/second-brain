# Task: EnterpriseRAG-Bench Integration for Second Brain

You are Claude Code operating in `C:\Users\ragha\Desktop\second-brain\` on a Windows/PowerShell environment.
Use PowerShell syntax for all shell commands. Python virtualenv is active.

---

## 1. What Second Brain Is

Second Brain is an authorization-native enterprise RAG platform. Its core architectural thesis:
RBAC is enforced **inside** the turbovec Rust/SIMD search kernel, not as a post-retrieval filter.
That is the primary technical differentiator — not a feature flag, the kernel itself gates retrieval.

**Stack:**
- API layer: FastAPI (`app/main.py`)
- Vector kernel: turbovec (custom Rust/SIMD), hybrid BM25 + vector retrieval fused via RRF
- Embeddings: BGE (bge-base-en-v1.5)
- Pipeline: three-agent Planner → Generator → Evaluator
- LLM routing: Groq only (direct API, key prefix `gsk_`); all available models are reasoning models
  that burn 400–600 tokens on `<think>` blocks before JSON output — `strip_think_blocks()` in
  `app/agents/json_utils.py` handles this at all 4 parse sites
- Connectors: Slack, Notion, GitHub, Google Drive, local files, Postgres
- Active corpus: 10,019 chunks (10,000 Postgres + 19 authoritative)
- RBAC production config: `rbac_default_policy="deny"` — authoritative chunks bypass this for
  authenticated users; all other chunks require explicit permission grants

**Known bugs (do not fix unless Phase 0 requires it):**
- Blocking ingestion: embedding runs synchronously inside the asyncio event loop → full server
  outage during large batch ingestion (~3.5 min for 10k docs). Ingest in batches of ≤500 docs
  and add a 10-second sleep between batches to mitigate until the async fix is committed.
- BM25 persistence: `_bm25_corpus` is in-memory. It is silently empty after a server restart
  until re-ingestion. Confirm the index is populated before any query run.
- Groq 429 rate limits: free tier, no fallback. Add throttling (max 3 concurrent query requests,
  5-second backoff on 429) in all batch scripts.
- `ragas` package not installed → 4 pre-existing test failures. Do not install ragas;
  these failures are known and unrelated to this task.

**GitHub:** `github.com/Ayushman-Raghav/second-brain`

---

## 2. What EnterpriseRAG-Bench Is

EnterpriseRAG-Bench (`onyx-dot-app/EnterpriseRAG-Bench`) is the authoritative public benchmark
for enterprise RAG on internal corporate documents. 500,000+ documents + 500 benchmark questions
simulating a fictitious company called "Redwood Inference" (AI model inference SaaS).

**Dataset location:**
- GitHub releases: `https://github.com/onyx-dot-app/EnterpriseRAG-Bench/releases/latest`
- HuggingFace: `https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench`
- Previous work used the Confluence subset only (~5,189 docs, 16,722 chunks). This task expands scope.

**Document ID format:** Every document filename is prefixed with `dsid_<sha>_<semantic_name>.txt`.
These `dsid_` IDs are what the evaluation harness uses as ground truth. They must be preserved
through ingestion and mapped back to Second Brain's internal chunk IDs during answer reporting.

**9 source types in the corpus:**

| Source | Volume |
|--------|--------|
| Slack | 275,000 |
| Gmail | 120,000 |
| Linear | 35,000 |
| Google Drive | 25,000 |
| HubSpot | 15,000 |
| Fireflies | 10,000 |
| GitHub | 8,000 |
| Jira | 6,000 |
| Confluence | 5,000 |

**10 question types (500 questions total) in `questions.jsonl`:**

| Type | Count | What it stresses |
|------|-------|-----------------|
| Basic | 175 | Single gold doc, keyword overlap high |
| Semantic | 125 | Paraphrase-style — known failure mode (Coverage@10=0.267) |
| Intra-Document Reasoning | 40 | Must combine distant sections of one doc |
| Project Related | 40 | Multi-doc aggregation within a project cluster |
| Constrained | 30 | Many relevant-looking docs; qualifiers filter to one correct answer |
| Conflicting Info | 20 | Docs contradict — must reconcile, not hallucinate |
| Completeness | 20 | Must retrieve ALL required docs; partial retrieval = wrong |
| Miscellaneous | 10 | Informal, off-topic, misfiled docs |
| High Level | 10 | No single gold doc; cross-corpus synthesis required |
| Info Not Found | 20 | Corpus doesn't contain the answer; must not hallucinate |

An additional 100 metadata-dependent questions live in `extra_questions.jsonl`.
These are excluded from the public leaderboard but are directly relevant to Second Brain's
RBAC differentiation claim.

**Question format (each line in `questions.jsonl`):**
```json
{
  "question_id": "qst_0001",
  "question_type": "basic",
  "question": "What is ...",
  "expected_doc_ids": ["dsid_abc123_filename.txt", "dsid_def456_filename.txt"],
  "gold_answer": "The answer is ...",
  "answer_facts": ["Fact 1", "Fact 2"],
  "source_types": ["confluence"]
}
```
Note: `expected_doc_ids` and `source_types` are absent for `high_level` and `info_not_found` types.

**Answer file format (what you produce for evaluation):**
```json
{"question_id": "qst_0001", "answer": "Your answer text...", "document_ids": ["dsid_abc", "dsid_def"]}
```
Each line is a JSON object. `document_ids` must use `dsid_` identifiers, not Second Brain's internal IDs.

**Official evaluation metrics (4):**
1. **Correctness** — holistic LLM judgment; answer must match gold answer's core substance
2. **Completeness** — % of `answer_facts` supported by the candidate answer
3. **Document Recall** — % of gold `expected_doc_ids` present in the candidate's `document_ids`
4. **Invalid Extra Documents** — count of docs in candidate's set that are neither gold nor
   classified as "valid" by the 3-judge evaluation consensus

**Previous metric (Coverage@10) is NOT an official metric.** It was a custom retrieval-only
diagnostic. Document Recall is the official analogue. Both are tracked in this task.

**Evaluation environment setup:**
```
# Clone into a sibling directory, NOT inside second-brain/
cd C:\Users\ragha\Desktop\
git clone https://github.com/onyx-dot-app/EnterpriseRAG-Bench.git
cd EnterpriseRAG-Bench
pip install -r requirements.txt

# Required env vars for the eval harness
$env:LLM_PROVIDER = "anthropic"        # Use Anthropic for eval quality (Groq burns quota)
$env:LLM_API_KEY = "<ANTHROPIC_KEY>"   # Ask user for their Anthropic key
$env:LLM_MODEL_NAME = "claude-sonnet-4-6"
$env:CHEAP_LLM_MODEL_NAME = "claude-haiku-4-5-20251001"
```

**Running evaluation:**
```
python -m src.scripts.answer_evaluation.metrics_based_eval `
    --answers-file answer_evaluation/second_brain_answers.jsonl `
    --parallelism 5 `
    --resume
```
Results write to `answer_evaluation/results.json`.

---

## 3. Working Constraints

These are non-negotiable. Do not proceed past a phase gate without confirming each criterion.

- **Read-only recon before any write or destructive operation.** Read and understand existing code
  before writing new code. Never overwrite a file without first viewing its current state.
- **All benchmarking code lives outside `second-brain/`.** Create a sibling directory
  `C:\Users\ragha\Desktop\second-brain-bench\` for all scripts, adapters, mapping tables,
  and results produced by this task. Do not modify Second Brain's core application code
  unless Phase 0 requires a specific bugfix listed above, and get user sign-off first.
- **Atomic commits per logical change.** Each commit does one thing. Nothing pushed without
  explicit user approval.
- **Report real results, not predicted ones.** Run the command. Report what happened.
  Do not predict what the numbers will be before seeing them.
- **HYPOTHESIS label** on any causal claim not yet supported by a completed experiment.
- **Hard stops:** if a phase gate fails, stop. Do not continue to the next phase.
  Report the failure, the cause, and what would be needed to proceed.
- **Token burn awareness:** every Second Brain query through Groq burns reasoning model tokens.
  500 questions × 3 agents × ~1000 tokens each ≈ 1.5M tokens. This will exhaust the free tier.
  Before Phase 2, confirm with the user how they want to handle Groq quota (run subsets by
  question type, or use a different provider for batch runs).

---

## 4. Phase 0 — Prerequisites Audit

**Goal:** Confirm Second Brain is ready to serve benchmark queries and no silent failures exist.
Do not write any new code in this phase. Read only.

### 4.1 Audit the /query endpoint

Read `app/main.py` and the query handler. Answer these questions:

1. What is the exact POST schema for a query? (path, required fields, auth headers)
2. What does the response JSON look like? Specifically:
   - Where is the answer text?
   - Where are the source documents returned?
   - What identifier does Second Brain use for source documents in its response?
3. Can a query be made without RBAC (e.g., with `rbac_default_policy="allow"` or by
   querying as a user with broad permissions)? We need to query across the full benchmark
   corpus without permissions blocking retrieval. Describe the cleanest way to do this
   without disabling RBAC enforcement globally.

### 4.2 Audit the ingestion pipeline

Read the ingestion code. Answer:

1. What is the entry point for ingesting a batch of documents (API endpoint or script)?
2. What metadata fields can be attached to a document at ingestion time?
3. Is there a field where we can store an external identifier (i.e., the `dsid_` string)?
4. What identifier does Second Brain assign to ingested chunks, and where is it stored?
5. Is there a way to query "which internal chunk IDs map to documents with external_id=X"?

### 4.3 Confirm BM25 index state

After a server restart, BM25 is empty until re-ingestion. Confirm:
- Does the current codebase have any persistence for the BM25 index between restarts?
- If not, flag this: all benchmark runs must start from a warm state (server not restarted
  after ingestion).

### 4.4 Confirm the existing Confluence benchmark index

Previous work ingested 5,189 Confluence docs producing 16,722 chunks. Confirm:
- Is this data still in the index?
- Are the corresponding `dsid_` identifiers preserved in metadata?
  (If previous ingestion did not preserve them, Phase 1 must re-ingest with the adapter.)

### Phase 0 Gate

Before continuing, report:
- [ ] Query endpoint schema (fields, auth, response structure)
- [ ] Source doc identifier returned in query response
- [ ] How to issue benchmark queries with broad permission scope
- [ ] Ingestion metadata capability (can we store `dsid_` as external_id?)
- [ ] BM25 persistence status
- [ ] Whether existing Confluence data has `dsid_` metadata preserved

If any of these are unclear, read more code before proceeding. Do not proceed to Phase 1
without the user confirming the Phase 0 report is accurate.

---

## 5. Phase 1 — Corpus Ingestion with dsid_ Mapping

**Goal:** Ingest EnterpriseRAG-Bench documents into Second Brain with their `dsid_` identifiers
preserved in metadata, and produce a mapping table `dsid_to_internal.json` for use in Phase 2.

**Start with Confluence subset only.** This is ~5,000 docs, manageable volume, and provides
continuity with previous experiments. Expand to other source types only after Confluence
evaluation results are clean.

### 5.1 Download the Confluence slice

```powershell
# From C:\Users\ragha\Desktop\
# Download confluence_slice_0001.zip from the HuggingFace dataset
# or the GitHub release. Ask the user for the download URL if unclear.
# Extract to: C:\Users\ragha\Desktop\EnterpriseRAG-Bench-data\confluence\
```

### 5.2 Write the ingestion adapter

Create `C:\Users\ragha\Desktop\second-brain-bench\ingest_bench_corpus.py`.

This script must:

1. Walk the extracted directory, finding all `.txt` files whose names start with `dsid_`.
2. For each file:
   - Extract the `dsid_` identifier from the filename (everything up to and including the SHA):
     e.g., `dsid_a3f2c8b1_slack_channel_engineering_msg_42.txt` → `dsid_a3f2c8b1`
   - Read the file content (UTF-8, may start with a title line)
   - Build an ingestion payload with:
     - `content`: full file text
     - `external_id`: the full `dsid_` filename string (e.g., `dsid_a3f2c8b1_slack_channel_...txt`)
     - `source_type`: inferred from the parent directory name (e.g., `confluence`, `slack`)
     - `title`: first non-empty line of the file
   - POST to Second Brain's ingestion endpoint
   - On success, record `{ "dsid": "<full dsid filename>", "internal_id": "<returned id>" }`
     in a running list
3. Batch in groups of 100 documents. Sleep 10 seconds between batches (avoid blocking bug).
4. On any HTTP 5xx, retry after 30 seconds (up to 3 attempts), then log and skip.
5. On completion, write `dsid_to_internal.json` to `C:\Users\ragha\Desktop\second-brain-bench\`.
6. Print a final summary: total attempted, total succeeded, total skipped.

**Critical:** The `external_id` field must be the full dsid filename string
(e.g., `dsid_a3f2c8b1_confluence_wiki_engineering_runbook.txt`), not just the SHA prefix.
This is what the evaluation harness uses as the canonical document identifier.

If Second Brain's ingestion API does not support an `external_id` field, read the ingestion
code and add a `metadata` dict field with `{"external_id": "<dsid_filename>"}`. Do not
proceed until this mapping mechanism exists. Report what you found and the approach chosen.

### 5.3 Verify ingestion

After the batch completes:
- Confirm chunk count: query Second Brain for total indexed chunks. Expect ~16,000+ for
  Confluence (~3× doc count due to chunking).
- Spot-check 3 random `dsid_` entries in `dsid_to_internal.json`. For each, query Second
  Brain with a phrase from that document and confirm the internal chunk ID appears in results.
- Confirm BM25 index is populated (not empty).

### Phase 1 Gate

- [ ] `dsid_to_internal.json` exists and is non-empty
- [ ] Chunk count is plausible (≥10,000 for Confluence subset)
- [ ] 3 spot-checks passed
- [ ] BM25 is warm
- [ ] No silent mapping holes (every ingested doc has a `dsid_` entry)

---

## 6. Phase 2 — Batch Query Runner

**Goal:** Run all 500 benchmark questions through Second Brain's pipeline and produce
`second_brain_answers.jsonl` in EnterpriseRAG-Bench's answer format.

**Before starting:** Confirm with the user how to handle Groq quota for 500 questions.
Options:
1. Run by question type subset (start with the 175 Basic + 125 Semantic = 300 questions first)
2. Run overnight at low parallelism (1 concurrent query)
3. Use a different LLM provider for the generation step temporarily

Do not start the batch without explicit quota confirmation.

### 6.1 Write the batch query runner

Create `C:\Users\ragha\Desktop\second-brain-bench\run_bench_queries.py`.

This script must:

1. Read `questions.jsonl` from the EnterpriseRAG-Bench directory.
2. Read `dsid_to_internal.json` (from Phase 1).
3. Read `second_brain_answers.jsonl` if it exists (for resume: skip already-answered question_ids).
4. For each unanswered question:
   a. POST to Second Brain's `/query` endpoint with:
      - `query`: the `question` field from the benchmark
      - Auth headers as determined in Phase 0
      - Appropriate permission scope (broad access for benchmark queries — see Phase 0.3)
   b. From the response, extract:
      - `answer_text`: the generated answer string
      - `source_doc_ids`: the internal chunk/document IDs returned by Second Brain
   c. Map `source_doc_ids` back to `dsid_` identifiers using `dsid_to_internal.json`.
      If an internal ID has no mapping, log it but do not crash.
   d. Append to `second_brain_answers.jsonl`:
      ```json
      {"question_id": "qst_XXXX", "answer": "<answer_text>", "document_ids": ["dsid_...", ...]}
      ```
5. Rate limiting: max 2 concurrent requests. On HTTP 429, wait 30 seconds before retry.
   On HTTP 5xx, wait 60 seconds and retry once. On second failure, log and write a null entry:
   `{"question_id": "qst_XXXX", "answer": null, "document_ids": []}`.
6. Log progress every 10 questions: `[N/500] question_id=qst_XXXX status=OK latency=Xs`.
7. Write to `second_brain_answers.jsonl` after each successful response (crash-safe appending).

### 6.2 Validate the answers file

Before running evaluation:
- Count lines in `second_brain_answers.jsonl`. Must match number of questions attempted.
- Confirm all `question_id` values are unique.
- Confirm no null answers exceed 5% of total (more than that indicates a systemic issue).
- Confirm `document_ids` arrays are non-empty for at least 80% of questions.
- Confirm at least 10 `document_ids` entries are valid `dsid_` format strings.

### Phase 2 Gate

- [ ] `second_brain_answers.jsonl` has ≥400 non-null entries
- [ ] All `question_id` values present and unique
- [ ] `document_ids` non-empty for ≥80% of entries
- [ ] `dsid_` format confirmed in at least 10 spot-checks
- [ ] Null/error rate reported and user informed

---

## 7. Phase 3 — Official Evaluation Run

**Goal:** Run EnterpriseRAG-Bench's evaluation harness against `second_brain_answers.jsonl`
and produce a per-type breakdown of all 4 official metrics.

### 7.1 Copy answers file into the eval directory

```powershell
Copy-Item `
  "C:\Users\ragha\Desktop\second-brain-bench\second_brain_answers.jsonl" `
  "C:\Users\ragha\Desktop\EnterpriseRAG-Bench\answer_evaluation\second_brain_answers.jsonl"
```

### 7.2 Run the evaluation

```powershell
cd C:\Users\ragha\Desktop\EnterpriseRAG-Bench
python -m src.scripts.answer_evaluation.metrics_based_eval `
    --answers-file answer_evaluation/second_brain_answers.jsonl `
    --parallelism 5 `
    --resume
```

This uses Anthropic (set in env vars in the Prerequisites section). Do NOT use Groq for
the evaluation step — the eval harness runs 3-judge consensus per question, which multiplies
token usage dramatically. Use the Anthropic key for eval.

### 7.3 Parse and break down results

Read `answer_evaluation/results.json`. For each question type, compute:

| Question Type | Count | Correctness | Completeness | Doc Recall | Invalid Extra Docs |
|---|---|---|---|---|---|
| basic | | | | | |
| semantic | | | | | |
| intra_document_reasoning | | | | | |
| project_related | | | | | |
| constrained | | | | | |
| conflicting_info | | | | | |
| completeness | | | | | |
| miscellaneous | | | | | |
| high_level | | | | | |
| info_not_found | | | | | |
| **TOTAL** | 500 | | | | |

Write this breakdown to `C:\Users\ragha\Desktop\second-brain-bench\eval_results_by_type.md`.

Also produce a separate comparison table:

| Metric | Previous (diagnostic / retrieval-only) | Official (this run) |
|--------|----------------------------------------|---------------------|
| Semantic Coverage@10 | 0.267 | — |
| Overall Doc Recall | — | TBD |
| Semantic Doc Recall | — | TBD |
| Correctness (overall) | — | TBD |
| Completeness (overall) | — | TBD |

### 7.4 Flag regressions vs. previous diagnostic

On the frozen 23-question diagnostic (15 semantic + 4 constrained + 4 conflicting), the
internal benchmark showed retrieval Coverage@10 of 0.267 for semantic, 0.833 overall.
Document Recall on the official benchmark at these same types should be comparable.
If official Doc Recall for semantic questions is significantly higher than 0.267, the
semantic failure was being understated by the diagnostic set. If it is lower, the failure
is worse than previously measured. Flag which scenario occurred and why it matters.

### Phase 3 Gate

- [ ] `eval_results_by_type.md` written with all 10 types populated
- [ ] Per-type breakdown reviewed and anomalies flagged
- [ ] Comparison table completed
- [ ] User shown full results before any claim is made about platform performance

---

## 8. Phase 4 — RBAC Differentiation Test

**Goal:** Run Second Brain against the 100 metadata-dependent questions in `extra_questions.jsonl`
and demonstrate RBAC-gated retrieval as a scored, reproducible differentiator.

These questions are excluded from the public leaderboard, which means no other leaderboard
entrant is optimizing for them. A strong score here is a defensible, unique claim.

### 8.1 Understand what "metadata-dependent" means for these questions

Read `extra_questions.jsonl` (first 10 lines). Determine:
- What metadata fields do these questions reference? (author, department, date, access level, etc.)
- Do Second Brain's ingested documents have the necessary metadata in their chunks to answer these?
- If the metadata is not present in the ingested content, flag this and report what metadata
  fields would need to be extracted and indexed.

### 8.2 Design a permission model for the benchmark

The RBAC test requires at least two distinct user permission levels:
- **User A (broad access):** can retrieve documents across all source types
- **User B (restricted):** can only retrieve documents from one or two source types

Set up these two user profiles in Second Brain's RBAC system (as they are configured in
the existing auth/RBAC code — do not build new RBAC features).

### 8.3 Run extra_questions.jsonl under both permission levels

For each question in `extra_questions.jsonl`:
1. Run under User A (broad access) → `extra_answers_broad.jsonl`
2. Run under User B (restricted) → `extra_answers_restricted.jsonl`

Apply the same rate limiting and resume logic from Phase 2.

### 8.4 Evaluate both answer sets

```powershell
# User A (broad)
python -m src.scripts.answer_evaluation.metrics_based_eval `
    --answers-file answer_evaluation/extra_answers_broad.jsonl

# User B (restricted)
python -m src.scripts.answer_evaluation.metrics_based_eval `
    --answers-file answer_evaluation/extra_answers_restricted.jsonl
```

Report:
- User A scores (expected: higher)
- User B scores (expected: lower, specifically Doc Recall should drop for restricted-source questions)
- The delta between the two represents RBAC precision: relevant docs withheld correctly from
  restricted users, and score degradation is not from hallucination but from correct access control.

Write findings to `C:\Users\ragha\Desktop\second-brain-bench\rbac_differentiation.md`.

### Phase 4 Gate

- [ ] Metadata field analysis complete (what's present vs. missing)
- [ ] Both permission profiles configured
- [ ] Both answer files produced and evaluated
- [ ] Delta between User A and User B documented
- [ ] RBAC differentiation claim is quantified, not asserted

---

## 9. Phase 5 — Spec Reconciliation Report

**Goal:** Produce an honest audit of what the benchmark results say about the current spec
claims, so that any client-facing document is accurate before handoff.

### 9.1 Known false claims in the spec (from previous audits)

The file `SecondBrain_Client_Ready_Spec.docx` contains these confirmed inaccuracies:
1. **Cross-encoder reranker** — listed in the component table, does not exist in codebase.
   The EnterpriseRAG-Bench Constrained question type (Type 5) is where a reranker matters most.
   Report what Doc Recall score Second Brain achieved on constrained questions without a reranker,
   and what the theoretical ceiling is with a reranker in place.
2. **SSO** — listed under Auth Service, not implemented.
3. **Architecture diagram** — shows old flow (Retrieval → Reranker → Context Builder → Model Router),
   not the actual Planner → Generator → Evaluator pipeline.

### 9.2 Reconciliation output

For each spec claim, produce one of:
- **CONFIRMED:** benchmark results support the claim
- **UNCONFIRMED:** benchmark does not test for this (note what would test it)
- **CONTRADICTED:** benchmark results contradict the claim (state the evidence)
- **FALSE (pre-existing):** already known to be incorrect before this benchmark run

Write to `C:\Users\ragha\Desktop\second-brain-bench\spec_reconciliation.md`.

Format:
```
## [Component or Claim]
Status: CONFIRMED / UNCONFIRMED / CONTRADICTED / FALSE (pre-existing)
Evidence: [what the benchmark showed, or what test would resolve this]
Recommended correction: [exact change to make to the spec]
```

### 9.3 Produce a clean performance summary

Write `C:\Users\ragha\Desktop\second-brain-bench\performance_summary.md` with:
- Official benchmark name and version (EnterpriseRAG-Bench, arXiv 2605.05253)
- Dataset used (Confluence subset, full corpus, or subset description)
- Date of evaluation run
- All 4 official metrics (overall + per question type)
- RBAC differentiation results (Phase 4)
- Known limitations and what they mean for client use cases
- What is not yet measured (e.g., full 500K corpus, GPU-accelerated embedding, Slack/Gmail sources)

This document is for Ayushman's use in customer conversations. It must be accurate. Do not
include numbers that are predicted or rounded. Do not include claims about components that
are not in the codebase. Do not omit known limitations.

### Phase 5 Gate

- [ ] All 3 pre-existing false claims addressed with recommendations
- [ ] Spec reconciliation covers every component in the spec's component table
- [ ] Performance summary is factually accurate against the benchmark results
- [ ] User has reviewed and confirmed before this is used externally

---

## 10. Technical Reference

### Second Brain query endpoint (to be confirmed in Phase 0)

```http
POST /query
Authorization: Bearer <token>
Content-Type: application/json

{
  "query": "What is the Redwood Inference deployment SLA?",
  "user_id": "<benchmark_user_id>",
  "permission_level": "broad"
}
```

Expected response shape (confirm against actual code):
```json
{
  "answer": "...",
  "sources": [
    { "chunk_id": "...", "doc_id": "...", "text": "...", "score": 0.87 }
  ],
  "pipeline_trace": { ... }
}
```

### dsid_ identifier extraction (Python)

```python
import re

def extract_dsid(filename: str) -> str:
    """
    From 'dsid_a3f2c8b1_confluence_wiki_runbook.txt'
    returns 'dsid_a3f2c8b1_confluence_wiki_runbook.txt' (full filename as canonical ID)
    """
    if not filename.startswith("dsid_"):
        raise ValueError(f"Not a dsid filename: {filename}")
    return filename  # The full filename IS the canonical ID used by the eval harness

def extract_sha(filename: str) -> str:
    """Extract just the SHA component for display/logging"""
    match = re.match(r"dsid_([a-f0-9]+)_", filename)
    return match.group(1) if match else filename
```

### Mapping table format (`dsid_to_internal.json`)

```json
{
  "dsid_a3f2c8b1_confluence_wiki_runbook.txt": {
    "internal_doc_id": "doc_abc123",
    "internal_chunk_ids": ["chunk_001", "chunk_002", "chunk_003"],
    "source_type": "confluence",
    "ingestion_timestamp": "2026-09-15T14:30:00Z"
  }
}
```

Store all internal chunk IDs per document so that when Second Brain returns a chunk ID,
you can look up which `dsid_` document it belongs to.

### Rate-limit-safe query wrapper (Python)

```python
import time
import requests

def query_second_brain(query: str, headers: dict, base_url: str,
                       max_retries: int = 3) -> dict | None:
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                f"{base_url}/query",
                json={"query": query},
                headers=headers,
                timeout=120  # reasoning models are slow
            )
            if resp.status_code == 429:
                wait = 30 * (attempt + 1)
                print(f"  429 rate limit. Waiting {wait}s...")
                time.sleep(wait)
                continue
            if resp.status_code >= 500:
                wait = 60
                print(f"  5xx error ({resp.status_code}). Waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.Timeout:
            print(f"  Timeout on attempt {attempt+1}")
            time.sleep(30)
    return None
```

### File paths reference

```
C:\Users\ragha\Desktop\
├── second-brain\                    # Second Brain codebase (read-only unless Phase 0 bugfix)
│   ├── app\
│   ├── .env
│   └── ...
├── EnterpriseRAG-Bench\             # Cloned benchmark repo
│   ├── questions.jsonl
│   ├── extra_questions.jsonl
│   ├── answer_evaluation\
│   │   ├── second_brain_answers.jsonl    # <- copy here before eval
│   │   └── results.json                  # <- eval output
│   └── ...
├── EnterpriseRAG-Bench-data\        # Downloaded corpus files
│   └── confluence\
│       └── confluence_slice_0001\
└── second-brain-bench\              # All benchmark scripts and outputs (created this task)
    ├── ingest_bench_corpus.py
    ├── run_bench_queries.py
    ├── dsid_to_internal.json
    ├── second_brain_answers.jsonl
    ├── extra_answers_broad.jsonl
    ├── extra_answers_restricted.jsonl
    ├── eval_results_by_type.md
    ├── rbac_differentiation.md
    ├── spec_reconciliation.md
    └── performance_summary.md
```

---

## 11. Phase Sequencing Summary

```
Phase 0 — Audit (read-only)
    └── Gate: endpoint schema + ingestion metadata capability confirmed
         │
Phase 1 — Corpus ingestion + dsid_ mapping
    └── Gate: dsid_to_internal.json populated, spot-checks pass
         │
Phase 2 — Batch query runner (confirm Groq quota first)
    └── Gate: second_brain_answers.jsonl ≥400 non-null, dsid_ format verified
         │
Phase 3 — Official evaluation
    └── Gate: per-type breakdown table complete, comparison to prior diagnostic done
         │
Phase 4 — RBAC differentiation (parallel, can run after Phase 3)
    └── Gate: quantified delta between broad and restricted permission scores
         │
Phase 5 — Spec reconciliation + performance summary
    └── Gate: user reviews and confirms before any external use
```

Start at Phase 0. Report the gate results to the user before advancing.
Do not skip phases. Do not advance past a failed gate without explicit user instruction.
