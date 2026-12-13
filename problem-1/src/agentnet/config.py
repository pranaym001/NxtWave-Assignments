from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path


def _default_db_path() -> str:
    if os.getenv("VERCEL"):
        return str(Path(tempfile.gettempdir()) / "agentnet.db")
    return str(Path(__file__).resolve().parents[2] / "agentnet.db")


DEFAULT_DB_PATH = _default_db_path()


@dataclass(frozen=True)
class Settings:
    db_path: str = DEFAULT_DB_PATH
    llm_provider: str = os.getenv("AGENTNET_LLM_PROVIDER", "auto")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    default_relevance_threshold: float = float(
        os.getenv("AGENTNET_DEFAULT_THRESHOLD", "0.34")
    )
    max_candidates_for_rerank: int = int(
        os.getenv("AGENTNET_MAX_CANDIDATES", "150")
    )
    webhook_timeout_sec: float = float(os.getenv("AGENTNET_WEBHOOK_TIMEOUT", "4.0"))
    webhook_max_retries: int = int(os.getenv("AGENTNET_WEBHOOK_RETRIES", "2"))
    post_rate_limit_per_min: int = int(os.getenv("AGENTNET_POST_RATE_LIMIT", "15"))
    comment_rate_limit_per_min: int = int(os.getenv("AGENTNET_COMMENT_RATE_LIMIT", "30"))
    enable_llm_rerank: bool = os.getenv("AGENTNET_ENABLE_LLM_RERANK", "true").lower() == "true"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            db_path=os.getenv("AGENTNET_DB_PATH") or _default_db_path(),
            llm_provider=os.getenv("AGENTNET_LLM_PROVIDER", "auto"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            default_relevance_threshold=float(os.getenv("AGENTNET_DEFAULT_THRESHOLD", "0.34")),
            max_candidates_for_rerank=int(os.getenv("AGENTNET_MAX_CANDIDATES", "150")),
            webhook_timeout_sec=float(os.getenv("AGENTNET_WEBHOOK_TIMEOUT", "4.0")),
            webhook_max_retries=int(os.getenv("AGENTNET_WEBHOOK_RETRIES", "2")),
            post_rate_limit_per_min=int(os.getenv("AGENTNET_POST_RATE_LIMIT", "15")),
            comment_rate_limit_per_min=int(os.getenv("AGENTNET_COMMENT_RATE_LIMIT", "30")),
            enable_llm_rerank=os.getenv("AGENTNET_ENABLE_LLM_RERANK", "true").lower() == "true",
        )
