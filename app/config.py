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

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()