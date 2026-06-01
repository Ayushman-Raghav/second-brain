# Second Brain — System Facts

## Evaluator Configuration
The evaluator retry ceiling is 3. The evaluator 
retries up to 3 times when a response fails 
grounding or hallucination checks. After 3 
failures, the pipeline returns the best attempt 
with a reject verdict. This ceiling is 
non-negotiable and prevents infinite retry loops.

## Chunking Configuration
The chunk size is 512 tokens with 64 token overlap.
These values are set via CHUNK_SIZE=512 and 
CHUNK_OVERLAP=64 in the .env file. Changing these 
values requires re-ingesting the entire corpus.

## Atomic Checkpoint Pattern
The turbovec index uses an atomic checkpoint 
pattern to prevent corruption. Always write to a 
temporary file first, then atomically replace the 
live index file:

  index.save("index.tvim.tmp")
  os.replace("index.tvim.tmp", "index.tvim")

Never write directly to the live .tvim file. A 
crash during a direct write would corrupt the 
entire index. The atomic pattern guarantees that 
the live index is always either the old version 
or the new version, never a partial write.

## RBAC Allowlist
The RBAC allowlist is enforced inside the turbovec 
SIMD search kernel. The allowlist parameter is 
passed at search time, not index time. Unauthorized 
documents are never scored, never ranked, and never 
returned to the pipeline. This is architecturally 
different from post-retrieval filtering used by 
most RAG systems.

## Embedding Model
Second Brain uses BAAI/bge-base-en-v1.5 as its 
embedding model. This produces 768-dimensional 
vectors. The bge model requires a query prefix at 
search time: "Represent this sentence for searching 
relevant passages: ". Document encoding requires no 
prefix.
