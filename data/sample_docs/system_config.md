# System Configuration

## Vector Database
- Engine: turbovec (Rust, SIMD, in-process)
- Previous engine: Qdrant (migrated away — required 
  separate service, post-retrieval permission filtering)
- Index file format: .tvim (single file, atomic checkpoints)
- Quantization: 4-bit (8x memory compression vs float32)

## Embeddings
- Model: all-MiniLM-L6-v2
- Dimensions: 384
- Chunk size: 512 tokens
- Chunk overlap: 64 tokens

## LLM Provider
- Provider: Groq
- Simple tier model: llama-3.1-8b-instant
- Medium tier model: llama-3.3-70b-versatile
- Complex tier model: llama-3.3-70b-versatile
- Daily token quota: 100,000 tokens (free tier)

## Evaluator
- Grounding threshold: 0.6
- Hallucination threshold: 0.6
- Max retry attempts: 3

## Retrieval
- Strategy: Hybrid (BM25 + turbovec vector search)
- Authoritative source boost: 1.3x
- Top-k retrieval: 5 chunks

## API
- Framework: FastAPI
- Base URL: http://127.0.0.1:8000
- Main endpoint: POST /api/v1/ask
- Benchmark endpoint: GET /api/v1/benchmarks
- Ingest endpoint: POST /api/v1/ingest