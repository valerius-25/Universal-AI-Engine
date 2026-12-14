from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Universal AI Agent Engine"
    app_env: str = "development"
    log_level: str = "INFO"
    auto_create_tables: bool = True
    auto_seed_on_startup: bool = False

    database_url: str = "postgresql+asyncpg://agent_engine:agent_engine@localhost:5432/agent_engine"

    # 1. Primary Global Cloud LLM (OpenAI / Gemini OpenAI-compatible / DeepSeek / OpenRouter)
    cloud_llm_provider_name: str = "openai_compatible"
    cloud_llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    cloud_llm_api_key: str = ""
    cloud_llm_default_model: str = "gemini-3.5-flash-lite"

    # 2. Backup Cloud API #1 (e.g. Groq Free Tier: https://api.groq.com/openai/v1)
    backup_llm_1_base_url: str = "https://api.groq.com/openai/v1"
    backup_llm_1_api_key: str = ""
    backup_llm_1_model: str = "openai/gpt-oss-120b"

    # 3. Backup Cloud API #2 (e.g. OpenRouter Free Tier: https://openrouter.ai/api/v1)
    backup_llm_2_base_url: str = "https://openrouter.ai/api/v1"
    backup_llm_2_api_key: str = ""
    backup_llm_2_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"

    # 4. Local Ollama (LAST RESORT emergency fallback OR Admin explicit override)
    ollama_base_url: str = "http://localhost:11434"
    ollama_default_model: str = "llama-3.1-8B"
    ollama_embedding_model: str = ""

    # Production behavior when ALL providers fail:
    # False by default -> never return fake AI text; return clean overloaded message instead.
    allow_mock_fallback: bool = False
    overloaded_message: str = (
        "AI models are currently overloaded. Your request will be processed later."
    )

    # Orchestrator & parallel LLM dispatch
    default_max_steps: int = 15
    default_step_timeout_seconds: int = 45
    default_step_max_retries: int = 1
    hitl_bulk_lead_threshold: int = 3
    enable_parallel_provider_spread: bool = True

    # RAG & Embeddings
    embedding_dim: int = 384
    embedding_provider: str = "local_hash"
    rag_chunk_size: int = 600
    rag_chunk_overlap: int = 100
    rag_top_k: int = 4

    # External lightweight search
    enable_live_web_search: bool = True
    web_search_timeout_seconds: int = 8

    # Routing defaults YAML
    routing_config_path: str = "config/routing_defaults.yaml"

    def load_routing_defaults(self) -> dict[str, Any]:
        path = Path(self.routing_config_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / path
        if not path.exists():
            return {
                "default": {
                    "primary_provider": self.cloud_llm_provider_name,
                    "primary_model": self.cloud_llm_default_model,
                    "fallback_provider": "ollama",
                    "fallback_model": self.ollama_default_model,
                    "temperature": 0.2,
                    "max_tokens": 1200,
                    "timeout_seconds": 30,
                    "max_retries": 1,
                },
                "agents": {},
                "pricing_per_1k": {},
            }
        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}


@lru_cache
def get_settings() -> Settings:
    return Settings()
