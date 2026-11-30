"""
Centralized configuration management for the Research Assistant Agent.

Loads environment variables from `.env` and exposes project paths, model
defaults, and runtime execution guardrails.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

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

    google_api_key: str
    model_name: str = "gemini-2.5-flash"
    temperature: float = 0.2
    max_iterations: int = 3
    checkpoint_db_path: Path = DATA_DIR / "checkpoints.sqlite"


def load_config(
    api_key_override: str | None = None,
    model_override: str | None = None,
    max_iterations_override: int | None = None,
) -> AgentConfig:
    """
    Build an AgentConfig using explicit overrides first, falling back to `.env`
    variables and sensible defaults.
    """
    api_key = (api_key_override or os.getenv("GOOGLE_API_KEY", "")).strip()
    model_name = (model_override or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")).strip()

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
        google_api_key=api_key,
        model_name=model_name,
        max_iterations=max_iterations,
        checkpoint_db_path=db_path,
    )
