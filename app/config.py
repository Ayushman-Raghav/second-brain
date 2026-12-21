from pydantic import Field, field_validator
from pydantic.aliases import AliasChoices
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # App
    app_name: str = "Second Brain"
    demo_mode: bool = False

    # Vector store
    indices_dir: str = "indices"

    # Embedding
    embedding_model: str = "BAAI/bge-base-en-v1.5"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Data
    data_dir: str = "./data/sample_docs"

    # LLM
    anthropic_api_key: str = ""
    groq_api_key: str = ""
    cerebras_api_key: str = ""

    # LLM provider endpoint (switch by changing .env)
    llm_base_url: str = "https://api.cerebras.ai/v1"

    # Model strings for each tier
    # Cerebras: "llama-3.1-8b", "llama-3.3-70b"
    # Groq:     "llama-3.1-8b-instant", "llama-3.3-70b-versatile"
    llm_small_model: str = "llama-3.1-8b"
    llm_mid_model: str = "gpt-oss-120b"
    llm_large_model: str = "gpt-oss-120b"

    # LLM models (legacy fields — kept for backward compat)
    planner_model: str = "llama-3.1-8b-instant"
    evaluator_model_override: str = Field(
        default="",
        validation_alias=AliasChoices("evaluator_model_override", "evaluator_model"),
    )

    # Evaluator split-provider config (overrides generator provider when set)
    evaluator_api_key: str = ""
    evaluator_base_url: str = ""

    @property
    def llm_api_key(self) -> str:
        return self.cerebras_api_key if self.cerebras_api_key else self.groq_api_key

    @property
    def get_evaluator_api_key(self) -> str:
        return self.evaluator_api_key if self.evaluator_api_key else self.llm_api_key

    @property
    def get_evaluator_base_url(self) -> str:
        return self.evaluator_base_url if self.evaluator_base_url else self.llm_base_url

    # Evaluator hard thresholds (version-controlled)
    # hallucination is a safety scale (1.0 = zero hallucination); see CLAUDE.md rule #7
    eval_grounding_threshold: float = 0.8
    eval_source_coverage_min: int = 1
    eval_hallucination_threshold: float = 1.0

    # Filed answer RRF boost factor
    filed_answer_boost: float = 1.5

    # Retrieval score boost for authoritative source chunks
    authoritative_source_boost: float = 1.3

    # RBAC
    rbac_default_policy: str = "deny"  # "allow" or "deny"

    # Observability endpoints expose every user's queries and answers.
    # Empty = endpoints disabled (403). Clients send it as X-Observability-Key.
    observability_api_key: str = ""

    # Slack connector
    slack_bot_token: str = ""
    slack_channel_id: str = ""
    slack_raw_dir: str = ".raw/slack"

    # Notion connector
    notion_api_key: str = ""
    notion_raw_dir: str = ".raw/notion"

    # GitHub connector
    github_token: str = ""
    github_repos: list[str] = []

    # Google Drive connector
    gdrive_credentials_path: str = "credentials/gdrive_credentials.json"
    gdrive_token_path: str = "credentials/gdrive_token.json"
    gdrive_page_size: int = 100
    gdrive_scopes: list[str] = [
        "https://www.googleapis.com/auth/drive.readonly"
    ]
    gdrive_supported_mime_types: list[str] = [
        "application/vnd.google-apps.document",
        "application/vnd.google-apps.presentation",
        "text/plain",
        "text/markdown",
        "application/pdf",
    ]

    # Postgres connector
    database_url: str = ""

    # Async ingestion pipeline
    ingestion_queue_maxsize: int = 200
    ingestion_max_retries: int = 3
    ingestion_retry_backoff_base: int = 2

    # Rate limiting
    rate_limit_ask: str = "20/minute"
    rate_limit_ingest: str = "10/minute"

    # Health
    health_queue_warn_threshold: float = 0.95

    # Conversation Intelligence
    conversation_model: str = "qwen3:8b"
    conversation_base_url: str = ""   # when blank, falls back to llm_base_url
    conversation_api_key: str = ""    # when blank, falls back to groq_api_key

    # Graphify knowledge graph
    graphify_enabled: bool = True
    graphify_graph_path: str = "graphify-out/graph.json"
    graphify_report_path: str = "graphify-out/GRAPH_REPORT.md"

    # RAGAS evaluation
    ragas_enabled: bool = True
    ragas_sample_size: int = 10
    ragas_llm_model: str = "groq/llama-3.3-70b-versatile"
    ragas_embedding_model: str = "BAAI/bge-base-en-v1.5"
    ragas_judge_provider: str = "anthropic"
    ragas_judge_model: str = "claude-haiku-4-5-20251001"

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