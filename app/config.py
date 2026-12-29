from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlencode

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = "development"
    demo_mode: bool = False
    log_level: str = "INFO"
    max_query_chars: int = 12_000

    openai_api_key: str | None = None
    openai_model: str = "gpt-6.1-sol"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_input_usd_per_m: float = 2.0
    openai_output_usd_per_m: float = 10.0
    openai_embedding_input_usd_per_m: float = 0.02

    nvidia_api_key: str | None = None
    nvidia_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_input_usd_per_m: float = 0.0
    nvidia_output_usd_per_m: float = 0.0

    chroma_persist_dir: Path = Path("./chroma_index")
    chroma_collection: str = "arxiv_papers"
    rag_top_k: int = Field(default=5, ge=1, le=20)
    summary_max_chunks: int = Field(default=14, ge=4, le=40)
    history_max_turns: int = Field(default=3, ge=0, le=6)
    # Multi-agent plans: each worker writes a short note for synthesis, so it can think less and
    # write less than the final answer. A worker whose note exceeds the timeout is recorded as
    # failed and synthesis continues with its retrieved evidence.
    final_reasoning_effort: Literal["low", "medium", "high"] = "medium"
    worker_reasoning_effort: Literal["low", "medium", "high"] = "low"
    worker_max_output_tokens: int = Field(default=900, ge=200, le=4_000)
    worker_timeout_seconds: float = Field(default=25.0, ge=5.0, le=120.0)
    # Evaluation only: pin every generation call to one provider for side-by-side comparison.
    router_force_provider: Literal["openai", "nvidia"] | None = None
    corpus_dir: Path = Path("./data/corpus_downloads")

    tavily_api_key: str | None = None
    tavily_mcp_url: str = "https://mcp.tavily.com/mcp/"

    sqlite_path: Path = Path("./data/app.db")
    seed_dir: Path = Path("./data/seed")

    @field_validator("openai_api_key", "nvidia_api_key", "tavily_api_key", mode="before")
    @classmethod
    def normalize_placeholder_secrets(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().lower() in {
            "",
            "replace-me",
            "changeme",
            "none",
        }:
            return None
        return value

    @property
    def has_generation_credentials(self) -> bool:
        return bool(self.openai_api_key and self.nvidia_api_key)

    @property
    def effective_demo_mode(self) -> bool:
        return self.demo_mode or not self.has_generation_credentials

    @property
    def tavily_endpoint(self) -> str | None:
        if not self.tavily_api_key:
            return None
        separator = "&" if "?" in self.tavily_mcp_url else "?"
        return f"{self.tavily_mcp_url}{separator}{urlencode({'tavilyApiKey': self.tavily_api_key})}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

