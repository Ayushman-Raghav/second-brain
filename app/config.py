from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # App
    app_name: str = "Second Brain"
    debug: bool = True

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "second_brain"

    # Embedding
    embedding_model: str = "all-MiniLM-L6-v2"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Data
    data_dir: str = "./data/sample_docs"

    # LLM (optional at Phase 1)
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    openrouter_api_key: str = ""

    # LLM models (override via .env)
    planner_model: str = "deepseek/deepseek-chat-v3-0324:free"
    generator_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    evaluator_model: str = "meta-llama/llama-3.3-70b-instruct:free"

    # Evaluator hard thresholds (version-controlled)
    eval_grounding_threshold: float = 0.8
    eval_source_coverage_min: int = 1
    eval_hallucination_threshold: float = 1.0

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()