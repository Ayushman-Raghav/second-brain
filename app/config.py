from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # App
    app_name: str = "Second Brain"
    debug: bool = True

    # Vector store
    indices_dir: str = "indices"

    # Embedding
    embedding_model: str = "all-MiniLM-L6-v2"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Data
    data_dir: str = "./data/sample_docs"

    # LLM
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    openrouter_api_key: str = ""
    xai_api_key: str = ""
    groq_api_key: str = ""

    # LLM models (override via .env)
    planner_model: str = "llama-3.3-70b-versatile"
    generator_model: str = "llama-3.3-70b-versatile"
    evaluator_model: str = "llama-3.3-70b-versatile"

    # Evaluator hard thresholds (version-controlled)
    eval_grounding_threshold: float = 0.8
    eval_source_coverage_min: int = 1
    eval_hallucination_threshold: float = 1.0

    # Filed answer RRF boost factor
    filed_answer_boost: float = 1.5

    # Retrieval score boost for authoritative source chunks
    authoritative_source_boost: float = 1.3

    # RBAC
    rbac_default_policy: str = "allow"  # "allow" or "deny"

    # Slack connector
    slack_bot_token: str = ""
    slack_channel_id: str = ""
    slack_raw_dir: str = ".raw/slack"
    slack_membership_resync_interval: int = 3600  # seconds

    # Notion connector
    notion_api_key: str = ""
    notion_raw_dir: str = ".raw/notion"

    # GitHub connector
    github_token: str = ""
    github_repos: list[str] = []

    @field_validator("github_repos", mode="before")
    @classmethod
    def _parse_github_repos(cls, v: object) -> object:
        if isinstance(v, str) and v:
            return [r.strip() for r in v.split(",") if r.strip()]
        return v

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
    )


settings = Settings()