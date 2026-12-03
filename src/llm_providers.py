"""
Free-tier LLM providers and fallback wrappers.

Supports:
- Google Gemini (free tier via Google AI Studio, with automatic retry/fallback on 503)
- Groq Cloud (free tier, no credit card needed)
- OpenRouter (:free models, no credit card needed)
"""

from __future__ import annotations

import json
import time
from typing import Any

import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import Field


# Free-tier models shown in the app (old Gemini 1.x/2.x models removed)
FREE_PROVIDER_CATALOG: dict[str, dict[str, Any]] = {
    "gemini": {
        "label": "Google Gemini (Free Tier)",
        "env_var": "GOOGLE_API_KEY",
        "key_url": "https://aistudio.google.com/app/apikey",
        "key_hint": "AIza...",
        "models": {
            "gemini-4-hydrogen": "Gemini 4 Hydrogen (Free — Fast & 1M Context)",
            "gemini-4-neon": "Gemini 4 Neon (Free — Stronger Reasoning)",
            "gemini-3.8-flash": "Gemini 3.8 Flash (Free)",
            "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite (Free — High Quota)",
            "gemini-3.7-flash": "Gemini 3.7 Flash (Free)",
            "gemini-3.5-flash": "Gemini 3.5 Flash (Free)",
            "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite (Free)",
            "gemini-flash-latest": "Gemini Flash Latest (Free)",
            "gemini-flash-lite-latest": "Gemini Flash-Lite Latest (Free)",
        },
    },
    "groq": {
        "label": "Groq Cloud (Free Tier)",
        "env_var": "GROQ_API_KEY",
        "key_url": "https://console.groq.com/keys",
        "key_hint": "gsk_...",
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "models": {
            "llama-3.3-70b-versatile": "Meta Llama 3.3 70B (Free — Fast)",
            "openai/gpt-oss-120b": "OpenAI GPT-OSS 120B (Free)",
            "llama-3.1-8b-instant": "Meta Llama 3.1 8B Instant (Free)",
        },
    },
    "openrouter": {
        "label": "OpenRouter (:free Tier)",
        "env_var": "OPENROUTER_API_KEY",
        "key_url": "https://openrouter.ai/keys",
        "key_hint": "sk-or-...",
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "models": {
            "meta-llama/llama-3.3-70b-instruct:free": "Meta Llama 3.3 70B (:free)",
            "qwen/qwen3-235b-a22b:free": "Qwen 3 235B (:free)",
            "deepseek/deepseek-chat-v3-0324:free": "DeepSeek V3 (:free)",
        },
    },
}

# Backup Gemini models to try if the selected one returns 503 (high demand)
GEMINI_FREE_FALLBACK_ORDER: list[str] = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-flash-latest",
]

# Retired Gemini prefixes we skip
OUTDATED_GEMINI_PREFIXES: tuple[str, ...] = (
    "gemini-1.0",
    "gemini-1.5",
    "gemini-2.0",
    "gemini-2.5",
    "gemini-pro",
)


def is_modern_free_gemini_model(model_id: str) -> bool:
    """Check if a Gemini model ID is a current free-tier text model."""
    mid = model_id.strip().lower().removeprefix("models/")
    if not mid.startswith("gemini-") or mid.startswith(OUTDATED_GEMINI_PREFIXES):
        return False
    skip_words = (
        "tts", "embedding", "imagen", "veo", "audio", "live",
        "aqa", "robotics", "computer-use", "pro", "argon", "carbon", "ultra",
    )
    if any(word in mid for word in skip_words):
        return False
    return any(word in mid for word in ("hydrogen", "neon", "flash"))


def discover_modern_free_gemini_models(api_key: str) -> dict[str, str]:
    """Start with our curated Gemini list and add any newer free models found on the key."""
    models = dict(FREE_PROVIDER_CATALOG["gemini"]["models"])
    key = (api_key or "").strip()
    if not key or "your_" in key:
        return models

    try:
        from google import genai

        client = genai.Client(api_key=key)
        for m in client.models.list():
            short_id = (getattr(m, "name", "") or "").removeprefix("models/")
            actions = getattr(m, "supported_actions", None)
            if actions and "generateContent" not in actions:
                continue
            if is_modern_free_gemini_model(short_id) and short_id not in models:
                models[short_id] = f"{short_id} (Free — Auto-Detected)"
    except Exception:
        pass

    return models


def detect_provider_from_key(api_key: str) -> str | None:
    """Guess the provider from the API key prefix (gsk_, sk-or-, AIza)."""
    key = (api_key or "").strip()
    if key.startswith("gsk_"):
        return "groq"
    if key.startswith("sk-or-"):
        return "openrouter"
    if key.startswith("AIza"):
        return "gemini"
    return None


def _to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [b.get("text", "") if isinstance(b, dict) else str(b) for b in content]
        return "\n".join(p for p in parts if p).strip()
    return str(content or "")


# --- Google Gemini wrapper with 503/429 fallback ---

class ResilientGeminiChatModel(BaseChatModel):
    """Wraps ChatGoogleGenerativeAI and tries backup free models if one hits 503."""

    api_key: str
    primary_model: str = "gemini-4-hydrogen"
    temperature: float = 0.2
    bound_tools: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "resilient-gemini-free"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ResilientGeminiChatModel":
        return ResilientGeminiChatModel(
            api_key=self.api_key,
            primary_model=self.primary_model,
            temperature=self.temperature,
            bound_tools=list(tools),
        )

    def _candidate_models(self) -> list[str]:
        candidates = [self.primary_model]
        # Also try -preview tag in case the key uses a preview endpoint
        if not self.primary_model.endswith(("-preview", "-latest")):
            candidates.append(f"{self.primary_model}-preview")
        for fb in GEMINI_FREE_FALLBACK_ORDER:
            if fb not in candidates:
                candidates.append(fb)
        return candidates

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_err: Exception | None = None
        candidates = self._candidate_models()

        for i, model_id in enumerate(candidates):
            try:
                llm = ChatGoogleGenerativeAI(
                    model=model_id,
                    google_api_key=self.api_key,
                    temperature=self.temperature,
                    max_retries=1,
                )
                runner = llm.bind_tools(self.bound_tools) if self.bound_tools else llm
                reply: AIMessage = runner.invoke(messages)
                return ChatResult(generations=[ChatGeneration(message=reply)])
            except Exception as exc:
                last_err = exc
                err_text = str(exc).upper()
                # Stop right away if the API key itself is wrong
                if any(code in err_text for code in ("API_KEY_INVALID", "PERMISSION_DENIED", "UNAUTHENTICATED")):
                    raise
                if i < len(candidates) - 1:
                    time.sleep(0.4)
                    continue

        raise RuntimeError(f"All free Gemini models are busy right now. Last error: {last_err}") from last_err


# --- OpenAI-compatible wrapper for Groq and OpenRouter ---

class OpenAICompatibleFreeChatModel(BaseChatModel):
    """Simple chat model using requests for Groq and OpenRouter free tiers."""

    provider: str
    api_key: str
    base_url: str
    primary_model: str
    fallback_models: list[str] = Field(default_factory=list)
    temperature: float = 0.2
    bound_tools: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return f"{self.provider}-free-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "OpenAICompatibleFreeChatModel":
        return OpenAICompatibleFreeChatModel(
            provider=self.provider,
            api_key=self.api_key,
            base_url=self.base_url,
            primary_model=self.primary_model,
            fallback_models=list(self.fallback_models),
            temperature=self.temperature,
            bound_tools=list(tools),
        )

    def _serialize_messages(self, messages: list[BaseMessage]) -> list[dict[str, Any]]:
        """Convert LangChain messages into the JSON format expected by Groq/OpenRouter."""
        out: list[dict[str, Any]] = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                out.append({"role": "system", "content": _to_text(msg.content)})
            elif isinstance(msg, HumanMessage):
                out.append({"role": "user", "content": _to_text(msg.content)})
            elif isinstance(msg, AIMessage):
                tcs = getattr(msg, "tool_calls", None) or []
                if tcs:
                    out.append(
                        {
                            "role": "assistant",
                            "content": _to_text(msg.content) or "",
                            "tool_calls": [
                                {
                                    "id": tc.get("id", f"call_{i}"),
                                    "type": "function",
                                    "function": {
                                        "name": tc.get("name", ""),
                                        "arguments": json.dumps(tc.get("args", {})),
                                    },
                                }
                                for i, tc in enumerate(tcs)
                            ],
                        }
                    )
                else:
                    out.append({"role": "assistant", "content": _to_text(msg.content)})
            elif isinstance(msg, ToolMessage):
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id,
                        "name": msg.name or "tool",
                        "content": _to_text(msg.content),
                    }
                )
        return out

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        candidates = [self.primary_model, *[m for m in self.fallback_models if m != self.primary_model]]
        msg_payload = self._serialize_messages(messages)
        tool_schemas = [convert_to_openai_tool(t) for t in self.bound_tools] if self.bound_tools else []

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/kimister12/Langgraph-Research-agent-test"
            headers["X-Title"] = "LangGraph Research Assistant"

        last_err: Exception | None = None
        for i, model_id in enumerate(candidates):
            body: dict[str, Any] = {
                "model": model_id,
                "messages": msg_payload,
                "temperature": self.temperature,
            }
            if tool_schemas:
                body["tools"] = tool_schemas
                body["tool_choice"] = "auto"

            try:
                resp = requests.post(self.base_url, headers=headers, json=body, timeout=45)
                if resp.status_code in {401, 403}:
                    raise ValueError(f"Invalid API key ({resp.status_code}) for {self.provider}: {resp.text}")
                if resp.status_code in {429, 500, 502, 503, 504} and i < len(candidates) - 1:
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:250]}")
                    time.sleep(0.5)
                    continue

                resp.raise_for_status()
                msg_data = resp.json()["choices"][0]["message"]
                text = msg_data.get("content") or ""
                raw_calls = msg_data.get("tool_calls") or []

                parsed_calls: list[dict[str, Any]] = []
                for idx, rc in enumerate(raw_calls):
                    fn = rc.get("function", {})
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        args_dict = {}
                    parsed_calls.append(
                        {
                            "name": fn.get("name", ""),
                            "args": args_dict,
                            "id": rc.get("id", f"call_{idx}"),
                        }
                    )

                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text, tool_calls=parsed_calls))])
            except ValueError:
                raise
            except Exception as exc:
                last_err = exc
                if i < len(candidates) - 1:
                    time.sleep(0.4)
                    continue

        raise RuntimeError(f"{self.provider.title()} request failed: {last_err}") from last_err
