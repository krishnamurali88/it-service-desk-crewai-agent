"""Central configuration, read once from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


# provider -> (default litellm model id, API key env var read by litellm)
PROVIDERS = {
    "groq": ("groq/llama-3.3-70b-versatile", "GROQ_API_KEY"),
    "xai": ("xai/grok-3-mini", "XAI_API_KEY"),
}


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "groq").lower())
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL"))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.1")))
    llm_max_tokens: int = field(default_factory=lambda: _int("LLM_MAX_TOKENS", 2000))
    llm_timeout: int = field(default_factory=lambda: _int("LLM_TIMEOUT_SECONDS", 90))

    # Knowledge base (LangChain + FAISS + FastEmbed)
    kb_docs_dir: Path = field(default_factory=lambda: Path(_env("KB_DOCS_DIR", str(ROOT / "KBDocs"))))
    kb_index_dir: Path = field(default_factory=lambda: Path(_env("KB_INDEX_DIR", str(ROOT / ".kb_index"))))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    kb_max_results: int = field(default_factory=lambda: _int("KB_MAX_RESULTS", 5))

    # Prompts
    prompt_file: Path = field(default_factory=lambda: Path(_env("PROMPT_FILE", str(ROOT / "prompts" / "system_prompt.md"))))
    skill_file: Path = field(default_factory=lambda: Path(_env("SKILL_FILE", str(ROOT / "skills" / "SKILL.md"))))

    # Conversation memory
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL"))
    memory_ttl_seconds: int = field(default_factory=lambda: _int("MEMORY_TTL_SECONDS", 7 * 86400))
    memory_max_messages: int = field(default_factory=lambda: _int("MEMORY_MAX_MESSAGES", 12))

    # Ticketing
    ticket_backend: str = field(default_factory=lambda: _env("TICKET_BACKEND", "jira").lower())  # jira | mock
    jira_base_url: str = field(default_factory=lambda: _env("JIRA_BASE_URL"))
    jira_project_key: str = field(default_factory=lambda: _env("JIRA_PROJECT_KEY"))
    jira_issue_type: str = field(default_factory=lambda: _env("JIRA_ISSUE_TYPE", "Task"))
    jira_email: str = field(default_factory=lambda: _env("JIRA_EMAIL"))
    jira_api_token: str = field(default_factory=lambda: _env("JIRA_API_TOKEN"))
    sns_topic_arn: str = field(default_factory=lambda: _env("SNS_TOPIC_ARN"))

    # Observability
    service_name: str = field(default_factory=lambda: _env("OTEL_SERVICE_NAME", "it-service-desk-crewai"))
    otlp_endpoint: str = field(default_factory=lambda: _env("OTEL_EXPORTER_OTLP_ENDPOINT"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO").upper())
    environment: str = field(default_factory=lambda: _env("DEPLOYMENT_ENVIRONMENT", "dev"))

    @property
    def model_id(self) -> str:
        if self.llm_model:
            return self.llm_model
        return PROVIDERS.get(self.llm_provider, PROVIDERS["groq"])[0]

    @property
    def api_key_env(self) -> str:
        return PROVIDERS.get(self.llm_provider, PROVIDERS["groq"])[1]


def get_settings() -> Settings:
    return Settings()
