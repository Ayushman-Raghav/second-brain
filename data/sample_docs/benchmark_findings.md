# Benchmark Tuning — Findings and Limitations

## Session Date
May 2026

## Known Limitations Identified

### 1. Groq Daily Token Quota
- Free tier: 100K tokens/day for 70B models
- Three-agent pipeline uses ~3K tokens per query
- Gives approximately 33 complex queries per day
- Resolution: Model router reduces this to ~90 queries/day

### 2. Simple Tier Latency
- Average latency: 77-150 seconds on free tier
- Caused by Groq rate-limit queue under heavy load
- Target was 30 seconds — not achievable on free tier
- Resolution: Paid Groq tier or streaming (streaming shipped)

### 3. 8B Evaluator False Negatives
- llama-3.1-8b-instant cannot reliably verify paraphrased
  technical claims against dense config chunks
- Rejects correct answers because it cannot match 
  paraphrased facts back to source text
- Resolution: Route simple and medium evaluator to MID model

### 4. Planner Over-classification
- 8B planner elevated simple queries to medium tier
- "Who owns X?" and config lookups classified as medium
- Resolution: Added explicit examples to planner prompt
- Simple accuracy improved from 43% to 100%

### 5. Corpus Gaps
- Config values not ingested (chunk size, thresholds)
- Ownership information not in knowledge base
- Resolution: Added ownership_manifest.md, system_config.md,
  connectors.md to corpus

### 6. Generator Padding
- Generator fills token budget with loosely related content
  when the core answer is shorter than the budget
- Degrades faithfulness scores on focused queries
- Resolution: Omission-over-synthesis rule in generator prompt

## Benchmark Results Post-Fix
- Faithfulness: 0.667 → 0.856 (+28%)
- Hallucination rate: 0.433 → 0.188 (-57%)
- Citation correctness: 1.000 throughout
- Planner simple accuracy: 43% → 100%