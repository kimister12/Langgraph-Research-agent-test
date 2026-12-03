"""
App settings loader.
Reads API keys and options from `.env` and sets up local project folders.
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

# Used by app.py to reload modules if Streamlit Cloud keeps an old version cached
__CONFIG_SCHEMA_VERSION__ = 6

# Main project folders
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR: Path = PROJECT_ROOT / "knowledge_base"
DATA_DIR: Path = PROJECT_ROOT / "data"

KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Load .env file if it exists
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class AgentConfig:
    """Stores the active settings for running the research agent."""

    provider: str = "gemini"
    api_key: str = ""
    model_name: str = "gemini-4-hydrogen"
    temperature: float = 0.2
    max_iterations: int = 3
    checkpoint_db_path: Path = DATA_DIR / "checkpoints.sqlite"

    @property
    def google_api_key(self) -> str:
        return self.api_key


def load_config(
    provider_override: str | None = None,
    api_key_override: str | None = None,
    model_override: str | None = None,
    max_iterations_override: int | None = None,
) -> AgentConfig:
    """Load config from arguments first, then fall back to .env and defaults."""
    detected = detect_provider_from_key(api_key_override or "")
    provider = (
        provider_override
        or detected
        or os.getenv("LLM_PROVIDER", "gemini")
    ).strip().lower()
    if provider not in FREE_PROVIDER_CATALOG:
        provider = "gemini"

    info = FREE_PROVIDER_CATALOG[provider]
    api_key = (api_key_override or os.getenv(info["env_var"], "")).strip()

    default_model = next(iter(info["models"].keys()))
    chosen_model = (
        model_override
        or os.getenv("LLM_MODEL")
        or os.getenv("GEMINI_MODEL")
        or default_model
    ).strip()

    # Ignore old Gemini 1.x / 2.x model names if left over in an old .env file
    if provider == "gemini" and chosen_model.lower().startswith(OUTDATED_GEMINI_PREFIXES):
        model_name = default_model
    else:
        model_name = chosen_model or default_model

    # Keep max tool loops between 1 and 6
    try:
        raw_iter = os.getenv("MAX_RESEARCH_ITERATIONS", "3")
        max_iter = (
            max_iterations_override
            if max_iterations_override is not None
            else max(1, min(6, int(raw_iter)))
        )
    except ValueError:
        max_iter = 3

    # SQLite path for saving chat history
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
        max_iterations=max_iter,
        checkpoint_db_path=db_path,
    )
