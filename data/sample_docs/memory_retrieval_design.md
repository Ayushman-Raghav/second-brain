## Summary: How Memory Guardrails Connect to Retrieval Scoring

Memory guardrails and retrieval scoring are directly
connected through two mechanisms:

1. The authoritative_source_boost (1.3x multiplier) is
   applied inside the turbovec SIMD search kernel at
   retrieval time. Chunks tagged as "authoritative" by
   the guardrails system score 30% higher than "generated"
   chunks in every search.

2. The composite confidence score (evaluator×0.30,
   retrieval×0.25, citation×0.20, freshness×0.15,
   agreement×0.10) gates whether generated content is
   ingested at all. Content that fails the gate never
   enters the knowledge base and therefore never affects
   retrieval scoring.

Result: guardrails determine what enters the knowledge
base and how it ranks. Retrieval scoring reflects those
trust decisions at query time.

---

# Memory Guardrails and Retrieval Scoring — Design

## The Problem: Memory Pollution
Without guardrails, generated answers ingested back into
the knowledge base cause epistemic drift:
- System retrieves summaries of summaries
- Generated interpretations replace authoritative sources
- Confidence scores become meaningless over time
- Knowledge drift is silent and hard to detect

## How Memory Guardrails Work

### Source Tagging
Every chunk is tagged with a source_type:
- authoritative: official docs, human-written sources
- generated: AI-generated answers
- distilled: summarised content
- user_authored: user-contributed notes
- inferred: AI-inferred information
- external: third-party sources

### Composite Confidence Score
Before any generated content is ingested, a composite
confidence score is computed:
- Evaluator score: 0.30 weight (primary trust signal)
- Retrieval score: 0.25 weight (retrieval quality)
- Citation density: 0.20 weight (grounding pressure)
- Freshness score: 0.15 weight (temporal validity)
- Source agreement: 0.10 weight (corroboration)

Ingestion thresholds:
- authoritative: no gate (always ingested)
- generated: composite score must exceed 0.75
- distilled: composite score must exceed 0.50
- inferred: composite score must exceed 0.75

### Decay Engine
Generated knowledge decays over time using exponential
decay: score = 0.5 ^ (age_days / half_life)

Half-lives by source type:
- authoritative: never decays
- user_authored: 90 days
- distilled: 30 days
- generated: 14 days
- inferred: 7 days

## How This Connects to Retrieval Scoring

The authoritative_source_boost (1.3x) is applied inside
the turbovec SIMD search kernel:
- Authoritative chunks score 30% higher than generated chunks
- This is enforced at retrieval time, not post-retrieval
- Governance is a retrieval property, not an app-layer check

Result: even if generated content passes the confidence
gate and is ingested, it ranks below authoritative sources
in retrieval. The system naturally prefers ground truth.

## Knowledge Promotion Pipeline
Generated answers can be promoted to authoritative:
generated → evaluated → approved → authoritative
Promotion requires passing the confidence gate and either
human approval or automated distillation verification.