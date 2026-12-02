"""
Centralized configuration management for the Research Assistant Agent.

Supports modern Free-Tier LLM providers (Google Gemini 3.x Free Tier, Groq Cloud
Free Tier, and OpenRouter `:free` models) with zero deprecated 1.x / 2.x model IDs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

from src.llm_providers import (
    FREE_PROVIDER_CATALOG,
    OUTDATED_GEMINI_PREFIXES,
    detect_provider_from_key,
)

# Schema stamp used by Streamlit Cloud hot-reload guard to refresh `sys.modules`
__CONFIG_SCHEMA_VERSION__ = 4

# Resolve project root regardless of current working directory
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR: Path = PROJECT_ROOT / "knowledge_base"
DATA_DIR: Path = PROJECT_ROOT / "data"

# Ensure runtime directories exist
KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Load .env file from project root if present
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class AgentConfig:
    """Immutable configuration snapshot for an agent execution run."""

    provider: str = "gemini"
    api_key: str = ""
    model_name: str = "gemini-4-hydrogen"
    temperature: float = 0.2
    max_iterations: int = 3
    checkpoint_db_path: Path = DATA_DIR / "checkpoints.sqlite"

    @property
    def google_api_key(self) -> str:
        """Backwards-compatible alias for `api_key`."""
        return self.api_key


def load_config(
    provider_override: str | None = None,
    api_key_override: str | None = None,
    model_override: str | None = None,
    max_iterations_override: int | None = None,
) -> AgentConfig:
    """
    Build an AgentConfig using explicit overrides first, falling back to `.env`
    variables and modern free-tier defaults.
    """
    inferred = detect_provider_from_key(api_key_override or "")
    provider = (
        provider_override
        or inferred
        or os.getenv("LLM_PROVIDER", "gemini")
    ).strip().lower()
    if provider not in FREE_PROVIDER_CATALOG:
        provider = "gemini"

    provider_meta = FREE_PROVIDER_CATALOG[provider]
    env_var_name = provider_meta["env_var"]

    api_key = (api_key_override or os.getenv(env_var_name, "")).strip()
    default_model = next(iter(provider_meta["models"].keys()))
    raw_model = (model_override or os.getenv("LLM_MODEL") or os.getenv("GEMINI_MODEL") or default_model).strip()

    # Block retired Gemini 1.x / 2.x strings if left in old environment variables
    if provider == "gemini" and raw_model.lower().startswith(OUTDATED_GEMINI_PREFIXES):
        model_name = default_model
    elif raw_model:
        model_name = raw_model
    else:
        model_name = default_model

    raw_max_iter = os.getenv("MAX_RESEARCH_ITERATIONS", "3")
    try:
        max_iterations = (
            max_iterations_override
            if max_iterations_override is not None
            else max(1, min(6, int(raw_max_iter)))
        )
    except ValueError:
        max_iterations = 3

    raw_db = os.getenv("CHECKPOINT_DB_PATH", "")
    if raw_db:
        db_path = Path(raw_db)
        if not db_path.is_absolute():
            db_path = PROJECT_ROOT / db_path
    else:
        db_path = DATA_DIR / "checkpoints.sqlite"

    db_path.parent.mkdir(parents=True, exist_ok=True)

    return AgentConfig(
        provider=provider,
        api_key=api_key,
        model_name=model_name,
        max_iterations=max_iterations,
        checkpoint_db_path=db_path,
    )
