# Hot Cache
**Written**: 2026-05-21T10:55:59.877259+00:00
**Status**: PASS | Confidence: 0.90

## Last Query
why did we choose turbovec over Qdrant?

## Key Findings
The decision to choose turbovec over Qdrant was made due to its ability to enforce Role-Based Access Control (RBAC) inside the SIMD search kernel, ensuring that documents outside a user's permission set are never scored or seen by the Large Language Model (LLM) [chunk_3], [chunk_4]. Additionally, turbovec compresses vectors to 4-bit, resulting in an 8x memory reduction [chunk_4]. This choice was made to improve RBAC performance, as noted in the meeting notes from May 2026 [chunk_3].

## Sources Cited
- notion/367cadf5-ffbf-80b8-b47e-d76698d5030b
- notion/367cadf5-ffbf-80f7-bdf2-e0b35003eea7

## Open Threads
(none)