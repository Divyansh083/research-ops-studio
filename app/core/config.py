from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Groq
    groq_api_key: str = ""
    # llama-3.3-70b-versatile was retired by Groq (404 model_not_found).
    llm_model: str = "openai/gpt-oss-120b"
    # Tried in this order when llm_model is out of tokens, retired or down. Groq
    # counts limits per model, so each entry adds capacity. Empty = no fallback.
    llm_fallback_models: str = "qwen/qwen3.8-27b,openai/gpt-oss-20b"
    # When every model is at its limit, wait up to this long for one to free up.
    llm_fallback_max_wait: int = 75
    llm_temperature: float = 0.0
    llm_timeout: int = 120
    llm_max_retries: int = 2
    # Long reports were cut off mid-sentence at the old hard-coded 2000.
    llm_max_tokens: int = 8192
    # Groq refuses (HTTP 413) a request it expects to use more than the model's
    # tokens-per-minute limit: 8000 on the free tier. Prompts are trimmed and
    # replies sized to fit. Set 0 when your tier has no such limit.
    llm_request_token_limit: int = 8000

    # Local embeddings
    embedding_model: str = "BAAI/bge-base-en-v1.5"

    # CORS
    cors_allowed_origins: str = (
        "http://localhost:3000,"
        "http://127.0.0.1:3000,"
        "http://localhost:3001,"
        "http://127.0.0.1:3001"
    )

    # ChromaDB
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection: str = "research_docs"

    # Agent limits
    max_search_results: int = 5
    max_rag_results: int = 5

    # Quality gate (LLM self-evaluation loops)
    quality_gate_enabled: bool = True
    quality_gate_min_score: float = 3.0
    quality_gate_max_retries: int = 2

    # Code sandbox
    code_sandbox_dir: str = "./.code_sandbox"
    # Overrides the policy preset's time limit when set (seconds).
    code_sandbox_timeout: int | None = None
    code_sandbox_python: str = ""

    # Sandbox security. CODE_SANDBOX_POLICY picks a preset (strict, standard,
    # permissive); the limits below override that preset only when set, so an
    # unset value keeps the preset's own limit.
    code_sandbox_policy: str = "standard"
    code_sandbox_max_memory_mb: int | None = None
    code_sandbox_max_output_bytes: int | None = None
    code_sandbox_max_files: int | None = None
    code_sandbox_allow_network: bool | None = None
    code_sandbox_audit_log: bool | None = None
    # How many past runs (each in workspace/runs/<id>/) to keep on disk.
    code_sandbox_keep_runs: int = 100

    # Local datasets
    dataset_root_dir: str = "./data"
    dataset_upload_dir: str = "./data/uploads"

    @field_validator(
        "code_sandbox_timeout",
        "code_sandbox_max_memory_mb",
        "code_sandbox_max_output_bytes",
        "code_sandbox_max_files",
        "code_sandbox_allow_network",
        "code_sandbox_audit_log",
        mode="before",
    )
    @classmethod
    def _blank_means_unset(cls, value):
        # `CODE_SANDBOX_TIMEOUT=` in .env should mean "use the preset", not fail.
        if isinstance(value, str) and not value.strip():
            return None
        return value

    # LangSmith (optional)
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "multi-agent-research-assistant"

    @property
    def llm_models(self) -> list[str]:
        """The main model followed by its fallbacks, without blanks or repeats."""
        names = [self.llm_model, *self.llm_fallback_models.split(",")]
        return list(dict.fromkeys(name.strip() for name in names if name.strip()))


settings = Settings()
