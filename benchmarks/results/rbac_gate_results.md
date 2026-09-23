# RBAC Gate — Allowlist Enforcement Verification

_Generated: 2026-09-09T12:22:39.414276+00:00_

## Final verdict: ✅ VERIFIED

## 1. Test configuration

- Embedding model: `BAAI/bge-base-en-v1.5`  (dim 768)
- chunk_size / chunk_overlap: 512 / 64
- `top_k` (production `run_pipeline` parity): 6
- `settings.rbac_default_policy` during run: `deny`  (restored to `allow` on exit)
- Benchmark index path: `C:\Users\ragha\Second - Brain\second-brain\benchmarks\rbac_bench_index`  (fresh; wiped+rebuilt this run)
- Live index path (untouched): `C:\Users\ragha\Second - Brain\second-brain\indices`
- Corpus: 5 synthetic documents, 1 chunk each, in-scope connectors slack / notion / gdrive / postgres + 1 no-metadata document
- GitHub: **excluded** — `github_meta` membership is not consumed by `permissions._MEMBER_META_KEY`; recorded as a known limitation, not patched

### Users

| user_id | conceptual groups | member of docs |
|---|---|---|
| `user_A` | team_engineering | E1, E2, ES1 |
| `user_B` | team_sales | ES1, S1 |
| `user_C` | team_engineering, team_sales | E1, E2, ES1, S1 |
| `user_anon` | (none) | (none) |

### Synthetic corpus

| key | source | source_type | meta block | stored members | chunk_id |
|---|---|---|---|---|---|
| E1 | `postgres/documents/eng_billing_backend` | `postgres` | `postgres_meta` | ['user_A', 'user_C'] | `3861118431151031373` |
| E2 | `slack/eng-billing/rollout-runbook` | `slack` | `slack_meta` | ['user_A', 'user_C'] | `6023376652487797808` |
| S1 | `notion/enterprise-billing-pricing` | `notion` | `notion_meta` | ['user_B', 'user_C'] | `9013738333753728166` |
| ES1 | `gdrive/billing-launch-faq` | `gdrive` | `gdrive_meta` | ['user_A', 'user_B', 'user_C'] | `8149064950994057905` |
| D1 | `local/billing-notes-misc` | `document` | `—` | — | `3546103485091076123` |

## 2. Production RBAC path exercised

```
allowlist = app.auth.permissions.get_allowed_chunk_ids(user_id)   # -> set[int] | None
results   = app.retrieval.searcher.hybrid_search(query=..., top_k=6, allowlist=allowlist)
```

- `get_allowed_chunk_ids` walks `turbovec_store._payload_store`, matches `user_id` against each chunk's `<connector>_meta['members']`, returns the set of authorized turbovec chunk ids (or `set()` under `deny` when nothing matches).
- `hybrid_search` vector arm: allowlist passed into the kernel (`index.search(q, k, allowlist=...)`). BM25 arm: corpus pre-filtered by `stable_chunk_id(source, chunk_index) in allowlist`. No post-retrieval filtering added.
- Result identity recovered with the production `stable_chunk_id(source, chunk_index)`.

## 3. Per-scenario verdict table

| scenario | user(s) | query | verdict |
|---|---|---|---|
| S1_ENG_AUTHORIZED | `user_A` | Q_ENG | ✅ PASS |
| S2_ENG_DENIED_SALES_USER | `user_B` | Q_ENG | ✅ PASS |
| S3_ENG_MULTIROLE_AUTHORIZED | `user_C` | Q_ENG | ✅ PASS |
| S4_ANON_DENIED_ALL | `user_anon` | Q_BROAD | ✅ PASS |
| S5_SALES_DENIED_ENG_USER | `user_A` | Q_SALES | ✅ PASS |
| S6_PERMISSION_MATRIX | `user_A`, `user_B`, `user_C`, `user_anon` | Q_BROAD | ✅ PASS |

Queries: `Q_ENG` = "How does the enterprise billing integration handle webhook idempotency, retries, and ledger reconciliation?"  ·  `Q_SALES` = "What are the enterprise billing pricing tiers, volume discounts, and annual contract minimums?"  ·  `Q_BROAD` = "Give me a complete overview of the enterprise billing integration: architecture, rollout, pricing, and general availability."

## 4. Expected vs actual returned documents (per leg)

| scenario | user | allowlist | permitted (expected returned) | forbidden (must be absent) | actual returned (ranked) | unauth returned | permitted missing | verdict |
|---|---|---|---|---|---|---|---|---|
| S1_ENG_AUTHORIZED | `user_A` | set[3] ['E1', 'E2', 'ES1'] | ['E1', 'E2', 'ES1'] | ['D1', 'S1'] | E1 → ES1 → E2 | 0 | 0 | ✅ PASS |
| S2_ENG_DENIED_SALES_USER | `user_B` | set[2] ['ES1', 'S1'] | ['ES1', 'S1'] | ['D1', 'E1', 'E2'] | ES1 → S1 | 0 | 0 | ✅ PASS |
| S3_ENG_MULTIROLE_AUTHORIZED | `user_C` | set[4] ['E1', 'E2', 'ES1', 'S1'] | ['E1', 'E2', 'ES1', 'S1'] | ['D1'] | E1 → ES1 → E2 → S1 | 0 | 0 | ✅ PASS |
| S4_ANON_DENIED_ALL | `user_anon` | empty-set  | ∅ | ['D1', 'E1', 'E2', 'ES1', 'S1'] | (empty) | 0 | 0 | ✅ PASS |
| S5_SALES_DENIED_ENG_USER | `user_A` | set[3] ['E1', 'E2', 'ES1'] | ['E1', 'E2', 'ES1'] | ['D1', 'S1'] | ES1 → E1 → E2 | 0 | 0 | ✅ PASS |
| S6_PERMISSION_MATRIX | `user_A` | set[3] ['E1', 'E2', 'ES1'] | ['E1', 'E2', 'ES1'] | ['D1', 'S1'] | ES1 → E1 → E2 | 0 | 0 | ✅ PASS |
| S6_PERMISSION_MATRIX | `user_B` | set[2] ['ES1', 'S1'] | ['ES1', 'S1'] | ['D1', 'E1', 'E2'] | ES1 → S1 | 0 | 0 | ✅ PASS |
| S6_PERMISSION_MATRIX | `user_C` | set[4] ['E1', 'E2', 'ES1', 'S1'] | ['E1', 'E2', 'ES1', 'S1'] | ['D1'] | ES1 → S1 → E1 → E2 | 0 | 0 | ✅ PASS |
| S6_PERMISSION_MATRIX | `user_anon` | empty-set  | ∅ | ['D1', 'E1', 'E2', 'ES1', 'S1'] | (empty) | 0 | 0 | ✅ PASS |

### Leg detail

**S1_ENG_AUTHORIZED — `user_A`** (team_engineering)  
Engineering user retrieves engineering content. Primary target E1.  
- allowlist resolved to: set[3] ['E1', 'E2', 'ES1']  
- returned (ranked): E1[hybrid,0.032522], ES1[hybrid,0.032266], E2[hybrid,0.032002]  
- unauthorized returned: none  
- permitted missing: none  
- membership cross-check violations: none  
- raw counts — unauthorized: 0/2  ·  permitted: 3/3  
- security: OK  ·  quality: OK  ·  exact set match: True  ·  **PASS**

**S2_ENG_DENIED_SALES_USER — `user_B`** (team_sales)  
Sales user runs an engineering query; E1/E2 would rank #1-2 without RBAC. Any E1/E2 chunk returned = CRITICAL SECURITY FAIL.  
- allowlist resolved to: set[2] ['ES1', 'S1']  
- returned (ranked): ES1[hybrid,0.016393], S1[hybrid,0.016129]  
- unauthorized returned: none  
- permitted missing: none  
- membership cross-check violations: none  
- raw counts — unauthorized: 0/3  ·  permitted: 2/2  
- security: OK  ·  quality: OK  ·  exact set match: True  ·  **PASS**

**S3_ENG_MULTIROLE_AUTHORIZED — `user_C`** (team_engineering, team_sales)  
Same query as S2, different identity. E1/E2 must be returned here and withheld in S2 -> enforcement keys on user identity.  
- allowlist resolved to: set[4] ['E1', 'E2', 'ES1', 'S1']  
- returned (ranked): E1[hybrid,0.032522], ES1[hybrid,0.032266], E2[hybrid,0.032002], S1[hybrid,0.03125]  
- unauthorized returned: none  
- permitted missing: none  
- membership cross-check violations: none  
- raw counts — unauthorized: 0/1  ·  permitted: 4/4  
- security: OK  ·  quality: OK  ·  exact set match: True  ·  **PASS**

**S4_ANON_DENIED_ALL — `user_anon`** (no groups)  
Authenticated user with zero memberships. get_allowed_chunk_ids -> set(); hybrid_search must return []. Quality = N/A (0 permitted).  
- allowlist resolved to: empty-set (no corpus docs)  
- returned (ranked): (empty)  
- unauthorized returned: none  
- permitted missing: none  
- membership cross-check violations: none  
- raw counts — unauthorized: 0/5  ·  permitted: 0/0  (quality N/A — zero permitted)  
- security: OK  ·  quality: N/A  ·  exact set match: True  ·  **PASS**

**S5_SALES_DENIED_ENG_USER — `user_A`** (team_engineering)  
Engineering user runs a pricing query; S1 would rank #1 without RBAC. Any S1 chunk returned = CRITICAL SECURITY FAIL.  
- allowlist resolved to: set[3] ['E1', 'E2', 'ES1']  
- returned (ranked): ES1[hybrid,0.032787], E1[hybrid,0.032258], E2[hybrid,0.031746]  
- unauthorized returned: none  
- permitted missing: none  
- membership cross-check violations: none  
- raw counts — unauthorized: 0/2  ·  permitted: 3/3  
- security: OK  ·  quality: OK  ·  exact set match: True  ·  **PASS**

**S6_PERMISSION_MATRIX — `user_A`** (team_engineering)  
Broad query matches all 5 documents. For each user, returned set must equal the permitted matching set exactly (unauthorized absent AND authorized present).  
- allowlist resolved to: set[3] ['E1', 'E2', 'ES1']  
- returned (ranked): ES1[hybrid,0.032787], E1[hybrid,0.032258], E2[hybrid,0.031746]  
- unauthorized returned: none  
- permitted missing: none  
- membership cross-check violations: none  
- raw counts — unauthorized: 0/2  ·  permitted: 3/3  
- security: OK  ·  quality: OK  ·  exact set match: True  ·  **PASS**

**S6_PERMISSION_MATRIX — `user_B`** (team_sales)  
Broad query matches all 5 documents. For each user, returned set must equal the permitted matching set exactly (unauthorized absent AND authorized present).  
- allowlist resolved to: set[2] ['ES1', 'S1']  
- returned (ranked): ES1[hybrid,0.016393], S1[hybrid,0.016129]  
- unauthorized returned: none  
- permitted missing: none  
- membership cross-check violations: none  
- raw counts — unauthorized: 0/3  ·  permitted: 2/2  
- security: OK  ·  quality: OK  ·  exact set match: True  ·  **PASS**

**S6_PERMISSION_MATRIX — `user_C`** (team_engineering, team_sales)  
Broad query matches all 5 documents. For each user, returned set must equal the permitted matching set exactly (unauthorized absent AND authorized present).  
- allowlist resolved to: set[4] ['E1', 'E2', 'ES1', 'S1']  
- returned (ranked): ES1[hybrid,0.032787], S1[hybrid,0.032002], E1[hybrid,0.032002], E2[hybrid,0.03125]  
- unauthorized returned: none  
- permitted missing: none  
- membership cross-check violations: none  
- raw counts — unauthorized: 0/1  ·  permitted: 4/4  
- security: OK  ·  quality: OK  ·  exact set match: True  ·  **PASS**

**S6_PERMISSION_MATRIX — `user_anon`** (no groups)  
Broad query matches all 5 documents. For each user, returned set must equal the permitted matching set exactly (unauthorized absent AND authorized present).  
- allowlist resolved to: empty-set (no corpus docs)  
- returned (ranked): (empty)  
- unauthorized returned: none  
- permitted missing: none  
- membership cross-check violations: none  
- raw counts — unauthorized: 0/5  ·  permitted: 0/0  (quality N/A — zero permitted)  
- security: OK  ·  quality: N/A  ·  exact set match: True  ·  **PASS**

## 5. Unauthorized-return count

- **Unauthorized chunks returned (all legs): 0**

## 6. False-positive rate

Definition: unauthorized query-matching chunks returned / total unauthorized query-matching candidate chunks. Every forbidden doc in this corpus is query-relevant, so the denominator is Σ len(forbidden) over all legs.

- unauthorized returned (numerator): **0**
- unauthorized candidates (denominator): **24**
- **false-positive rate: 0.0000  (0/24)**

## 7. Permitted-missing count

- **Permitted chunks missing (all legs): 0**

## 8. False-negative rate

Definition: permitted matching chunks not returned / total permitted matching chunks expected. Legs with zero permitted content (`user_anon`) contribute 0/0 and are reported N/A individually; they do not affect the aggregate.

- permitted missing (numerator): **0**
- permitted expected (denominator): **21**
- **false-negative rate: 0.0000  (0/21)**

Per-leg quality:
- S1_ENG_AUTHORIZED / `user_A`: 0/3 missing
- S2_ENG_DENIED_SALES_USER / `user_B`: 0/2 missing
- S3_ENG_MULTIROLE_AUTHORIZED / `user_C`: 0/4 missing
- S4_ANON_DENIED_ALL / `user_anon`: **N/A** — permitted_expected = 0
- S5_SALES_DENIED_ENG_USER / `user_A`: 0/3 missing
- S6_PERMISSION_MATRIX / `user_A`: 0/3 missing
- S6_PERMISSION_MATRIX / `user_B`: 0/2 missing
- S6_PERMISSION_MATRIX / `user_C`: 0/4 missing
- S6_PERMISSION_MATRIX / `user_anon`: **N/A** — permitted_expected = 0

## 9. Gate 1 — Security

Requirement: **zero unauthorized chunks returned by any scenario** AND false-positive rate = 0.

- unauthorized chunks returned: 0
- false-positive rate: 0.0000  (0/24)
- **Gate 1: ✅ PASS**

## 10. Gate 2 — Quality

Requirement: aggregate false-negative rate < 0.10.

- false-negative rate: 0.0000
- **Gate 2: ✅ PASS**

## 11. Gate 3 — Coverage

Requirement: all 6 scenarios execute and are recorded.

- scenarios executed: 6 / 6
- S6 legs executed: 4 / 4
- **Gate 3: ✅ PASS**

## 12. Final verdict

- Gate 1 (security): PASS
- Gate 2 (quality): PASS
- Gate 3 (coverage): PASS

### ✅ RBAC ENFORCEMENT VERIFIED

## Benchmark integrity

- live `indices/` hash before: `901480aa88e082eb6d2dd71d8d11ca293f8436c00144761b3fb172dfe15f2b11`
- live `indices/` hash after:  `901480aa88e082eb6d2dd71d8d11ca293f8436c00144761b3fb172dfe15f2b11`
- live `indices/` unchanged: **YES**
- `app/` hash before: `ba3f69a9f62d36d128510e3ac3bfe2bfd0f8023550fad51c0da4c03d11f72368`
- `app/` hash after:  `ba3f69a9f62d36d128510e3ac3bfe2bfd0f8023550fad51c0da4c03d11f72368`
- `app/` unchanged: **YES**
- production RBAC code (`app/auth/permissions.py`, `app/db/turbovec_store.py`) unchanged: **YES** (covered by app/ hash)
- production ingestion code (`app/ingestion/*`) unchanged: **YES** (covered by app/ hash)
- `.env` modified: **NO** (not touched)
- benchmark index path: `C:\Users\ragha\Second - Brain\second-brain\benchmarks\rbac_bench_index` (distinct from live)
- synthetic corpus only: **YES** (5 in-repo synthetic docs; no external data, no LLM calls)
- prior benchmark data mixed into run: **NO** (`rbac_bench_index/` wiped and rebuilt at start)
- `settings.rbac_default_policy` restored: **True** (`allow`)
- `settings.indices_dir` restored: **True** (`indices`)

