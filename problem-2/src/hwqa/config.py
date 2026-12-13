from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

SudoPolicy = Literal["never", "nopasswd_only", "prompt"]


@dataclass(frozen=True)
class Settings:
    """Runtime configuration loaded from environment variables or CLI flags."""

    llm_provider: str = os.getenv("HWQA_LLM_PROVIDER", "auto")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    sudo_policy: SudoPolicy = os.getenv("HWQA_SUDO_POLICY", "nopasswd_only")  # type: ignore[assignment]
    redact_identifiers: bool = os.getenv("HWQA_REDACT_IDENTIFIERS", "1") != "0"
    command_timeout_sec: float = float(os.getenv("HWQA_CMD_TIMEOUT", "5.0"))
    max_output_bytes: int = int(os.getenv("HWQA_MAX_OUTPUT_BYTES", "262144"))
    max_tool_rounds: int = int(os.getenv("HWQA_MAX_TOOL_ROUNDS", "5"))

    @classmethod
    def from_env(cls) -> "Settings":
        return cls()
