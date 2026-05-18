# Contract: POST /ask

**Service**: Second Brain API  
**Version**: post-001-agentic-harness-loop  
**Date**: 2026-05-18

The `/ask` endpoint is the primary interface for the agentic harness loop. Its external request schema is unchanged by this feature; the response schema gains `passed`, `failure_flag`, `source_provenance`, and `trace` fields (all additive, backward-compatible).

---

## Request

```
POST /ask
Content-Type: application/json
```

**Body**:

```json
{
  "query": "string (required, non-empty)"
}
```

**Errors**:
| Status | Condition |
|--------|-----------|
| 400 | `query` is empty or whitespace |
| 503 | Qdrant unavailable at request time |
| 500 | Unhandled pipeline error (logged with trace) |

---

## Response — PASS (200)

```json
{
  "answer": "The retention policy is 90 days [chunk_1]. Exceptions apply for legal holds [chunk_3].",
  "citations": ["chunk_1", "chunk_3"],
  "confidence": 0.91,
  "passed": true,
  "failure_flag": false,
  "critique": "",
  "source_provenance": ["policy_v4.pdf", "legal_guidance_2025.pdf"],
  "plan": {
    "expanded_query": "data retention policy duration and exceptions",
    "search_terms": ["retention", "policy", "legal hold"],
    "success_criteria": "State the retention duration and any exception conditions.",
    "token_budget": 800,
    "complexity": "simple",
    "permitted_scopes": ["policy_v4.pdf", "legal_guidance_2025.pdf"],
    "intent": "Find the data retention policy and its exceptions."
  },
  "evaluation": {
    "verdict": "PASS",
    "scores": {
      "grounding": 0.95,
      "source_coverage": 2,
      "rbac_compliance": true,
      "hallucination": 1.0
    },
    "critique": ""
  },
  "chunks_used": 6,
  "trace": [
    {
      "step": "generation",
      "attempt": 1,
      "timestamp": "2026-05-18T10:00:00.000Z",
      "tokens_used": 312,
      "result": "confidence:0.91",
      "critique": ""
    },
    {
      "step": "evaluation",
      "attempt": 1,
      "timestamp": "2026-05-18T10:00:01.500Z",
      "tokens_used": 180,
      "result": "PASS",
      "critique": ""
    },
    {
      "step": "outcome",
      "attempt": 1,
      "timestamp": "2026-05-18T10:00:01.510Z",
      "tokens_used": 0,
      "result": "passed",
      "critique": ""
    }
  ]
}
```

---

## Response — FAIL after retries (200)

The endpoint always returns HTTP 200 for completed pipeline runs. A failed pipeline is indicated by `failure_flag: true` in the body, not by a 4xx/5xx status.

```json
{
  "answer": "Based on available context, the retention period appears to be... [chunk_2]",
  "citations": ["chunk_2"],
  "confidence": 0.41,
  "passed": false,
  "failure_flag": true,
  "critique": "Grounding ratio 0.55 is below threshold 0.80. Claims in paragraphs 2 and 3 are not traceable to any provided chunk. RBAC: chunk_4 source 'hr_internal.pdf' is not in permitted_scopes.",
  "source_provenance": ["archive_2022.pdf"],
  "plan": { "...": "..." },
  "evaluation": {
    "verdict": "FAIL",
    "scores": {
      "grounding": 0.55,
      "source_coverage": 1,
      "rbac_compliance": false,
      "hallucination": 0.72
    },
    "critique": "Grounding ratio 0.55 is below threshold 0.80. RBAC violation: chunk_4 from 'hr_internal.pdf' not in permitted_scopes."
  },
  "chunks_used": 6,
  "trace": [
    {
      "step": "generation", "attempt": 1, "timestamp": "...", "tokens_used": 410, "result": "confidence:0.41", "critique": ""
    },
    {
      "step": "evaluation", "attempt": 1, "timestamp": "...", "tokens_used": 220, "result": "FAIL",
      "critique": "Grounding ratio 0.55 below 0.80. RBAC violation on chunk_4."
    },
    {
      "step": "retry", "attempt": 2, "timestamp": "...", "tokens_used": 0, "result": "retry",
      "critique": "Grounding ratio 0.55 below 0.80. RBAC violation on chunk_4."
    },
    {
      "step": "generation", "attempt": 2, "timestamp": "...", "tokens_used": 390, "result": "confidence:0.41", "critique": ""
    },
    {
      "step": "evaluation", "attempt": 2, "timestamp": "...", "tokens_used": 210, "result": "FAIL",
      "critique": "Grounding ratio still below threshold."
    },
    {
      "step": "retry", "attempt": 3, "timestamp": "...", "tokens_used": 0, "result": "retry",
      "critique": "Grounding ratio still below threshold."
    },
    {
      "step": "generation", "attempt": 3, "timestamp": "...", "tokens_used": 380, "result": "confidence:0.41", "critique": ""
    },
    {
      "step": "evaluation", "attempt": 3, "timestamp": "...", "tokens_used": 215, "result": "FAIL",
      "critique": "Grounding ratio still below threshold."
    },
    {
      "step": "outcome", "attempt": 3, "timestamp": "...", "tokens_used": 0, "result": "exhausted", "critique": "Grounding ratio still below threshold."
    }
  ]
}
```

---

## Field Reference

| Field | Type | Always present | Description |
|-------|------|---------------|-------------|
| `answer` | string | ✅ | Final response text with inline citations |
| `citations` | string[] | ✅ | Chunk identifiers cited in `answer` |
| `confidence` | float | ✅ | Generator's self-assessed confidence (last attempt) |
| `passed` | bool | ✅ | True iff evaluation verdict is PASS |
| `failure_flag` | bool | ✅ | True iff returned after retry exhaustion |
| `critique` | string | ✅ | Last evaluator critique; "" on PASS |
| `source_provenance` | string[] | ✅ | Distinct source doc identifiers contributing cited chunks |
| `plan` | object | ✅ | Full RetrievalContract from Planner |
| `evaluation` | object | ✅ | Last EvaluationVerdict (verdict, scores, critique) |
| `chunks_used` | int | ✅ | Total chunks passed to Generator |
| `trace` | object[] | ✅ | Ordered list of TraceEvent dicts (one per pipeline step) |

---

## Invariants

- `passed == true` → `failure_flag == false` and `critique == ""`
- `failure_flag == true` → `passed == false` and `critique != ""`
- Every `citations` entry is of the form `chunk_N` where N ≥ 1
- `source_provenance` is the de-duplicated set of `source` values from cited chunks
- `trace` contains at minimum one `generation` entry and one `evaluation` entry
- `trace` last entry is always of `step == "outcome"`
