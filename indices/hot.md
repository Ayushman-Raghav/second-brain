# Hot Cache
**Written**: 2026-05-21T14:25:50.035729+00:00
**Status**: PASS | Confidence: 0.85

## Last Query
why did we choose turbovec over Qdrant?

## Key Findings
We chose turbovec over Qdrant because turbovec enforces Role-Based Access Control (RBAC) inside the SIMD search kernel, ensuring that documents outside a user's permission set are never scored or seen by the Large Language Model (LLM) [chunk_1], [chunk_2]. This decision was made to improve performance and security. Additionally, the team agreed that the connector pattern is solid and generalises well after Slack and Notion connectors were implemented [chunk_2], [chunk_3].

## Sources Cited
- notion/367cadf5-ffbf-80f7-bdf2-e0b35003eea7
- notion/367cadf5-ffbf-80b8-b47e-d76698d5030b

## Open Threads
(none)