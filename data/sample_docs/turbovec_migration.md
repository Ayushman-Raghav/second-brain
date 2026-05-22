# Vector Store Migration: Qdrant → turbovec

## Decision Date
May 2026

## Why We Migrated

### Problems with Qdrant
- Required a separate running service (extra infrastructure)
- Enforced permissions post-retrieval (after candidate generation)
- Post-retrieval filtering degrades ranking quality
- Unauthorized documents are scored and then discarded —
  wasted compute and potential metadata leakage
- Network hop adds latency to every retrieval call

### Why turbovec Was Chosen

1. RBAC inside the SIMD search kernel
   - Authorization enforced during retrieval, not after
   - Unauthorized documents are never scored or ranked
   - Retrieval quality preserved under any permission constraint
   - No metadata leakage from ranking inference

2. In-process execution
   - No separate service to run or maintain
   - No network hop — runs inside the FastAPI process
   - Single .tvim index file with atomic checkpoints

3. Memory efficiency
   - 4-bit quantization: 8x memory compression vs float32
   - 384-dim vectors: ~192 bytes per vector vs ~1.5KB

4. Authoritative source boost
   - 1.3x score multiplier for authoritative chunks
   - Retrieval governance native to the search kernel

## Critical Constraints
- IDs must be uint64 — turbovec rejects other types
- Single writer — concurrent writes corrupt the index
- Always use atomic checkpoint pattern when saving

## Migration Result
- 18 tests written, all passing after migration
- RBAC now enforced at kernel level, not application layer
- Retrieval integrity preserved under complex permissions