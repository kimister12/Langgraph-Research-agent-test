"""
Curated Free-Tier LLM Providers & Automatic 503/429 Failover Wrappers.

Keeps all modern, non-deprecated Google Gemini 3.x Free-Tier models (strictly
filtering out retired `gemini-1.x` and `gemini-2.x` endpoints) alongside additional
100% Free-Tier providers (Groq Cloud and OpenRouter `:free` models).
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


# ==============================================================================
# Verified Active Free-Tier Model Catalogue (Outdated 1.x / 2.x Models Purged)
# ==============================================================================

FREE_PROVIDER_CATALOG: dict[str, dict[str, Any]] = {
    "gemini": {
        "label": "Google Gemini (Free Tier — AI Studio)",
        "env_var": "GOOGLE_API_KEY",
        "key_url": "https://aistudio.google.com/app/apikey",
        "key_hint": "AIza...",
        "models": {
            "gemini-4-hydrogen": "Gemini 4 Hydrogen (Free — Fast Agentic Workhorse, 1M Context)",
            "gemini-4-neon": "Gemini 4 Neon (Free — Deep Reasoning & Agent Loops, 1M Context)",
            "gemini-3.8-flash": "Gemini 3.8 Flash (Free — Latest 3.x Agentic Flash)",
            "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite (Free — Highest Quota / Low Latency)",
            "gemini-3.7-flash": "Gemini 3.7 Flash (Free Tier)",
            "gemini-3.5-flash": "Gemini 3.5 Flash (Free Tier)",
            "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite (Free — Lightweight)",
            "gemini-flash-latest": "Gemini Flash Latest (Free — Auto-Updated Alias)",
            "gemini-flash-lite-latest": "Gemini Flash-Lite Latest (Free — Auto-Updated Alias)",
        },
    },
    "groq": {
        "label": "Groq Cloud (Free Tier — No Credit Card)",
        "env_var": "GROQ_API_KEY",
        "key_url": "https://console.groq.com/keys",
        "key_hint": "gsk_...",
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "models": {
            "llama-3.3-70b-versatile": "Meta Llama 3.3 70B Versatile (Free — Ultra-Fast LPU)",
            "openai/gpt-oss-120b": "OpenAI GPT-OSS 120B (Free Tier)",
            "llama-3.1-8b-instant": "Meta Llama 3.1 8B Instant (Free — Highest Quota)",
        },
    },
    "openrouter": {
        "label": "OpenRouter (:free Tier — No Credit Card)",
        "env_var": "OPENROUTER_API_KEY",
        "key_url": "https://openrouter.ai/keys",
        "key_hint": "sk-or-...",
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "models": {
            "meta-llama/llama-3.3-70b-instruct:free": "Meta Llama 3.3 70B Instruct (:free)",
            "qwen/qwen3-235b-a22b:free": "Qwen 3 235B A22B (:free)",
            "deepseek/deepseek-chat-v3-0324:free": "DeepSeek V3 Chat (:free)",
        },
    },
}

# Ordered failover chain across modern free Gemini endpoints when one hits 503 high demand
GEMINI_FREE_FALLBACK_ORDER: list[str] = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-flash-latest",
]

# Prefixes of retired/outdated Gemini generations that must never appear
OUTDATED_GEMINI_PREFIXES: tuple[str, ...] = (
    "gemini-1.0",
    "gemini-1.5",
    "gemini-2.0",
    "gemini-2.5",
    "gemini-pro",
)


def is_modern_free_gemini_model(model_id: str) -> bool:
    """
    Return True ONLY for non-deprecated Gemini 4 (Hydrogen / Neon) and Gemini 3.x+
    Flash / Flash-Lite text models eligible for Google AI Studio's Free Tier.
    """
    mid = model_id.strip().lower().removeprefix("models/")
    if not mid.startswith("gemini-"):
        return False
    if mid.startswith(OUTDATED_GEMINI_PREFIXES):
        return False
    excluded_tags = (
        "tts", "embedding", "imagen", "veo", "audio", "live",
        "aqa", "robotics", "computer-use", "pro", "argon", "carbon", "ultra",
    )
    if any(tag in mid for tag in excluded_tags):
        return False
    return any(tok in mid for tok in ("hydrogen", "neon", "flash"))


def discover_modern_free_gemini_models(api_key: str) -> dict[str, str]:
    """
    Return curated modern Free-Tier Gemini models, enriched with any newly released
    3.x/4.x free Flash models available on the user's key (excluding all 1.x/2.x).
    """
    merged = dict(FREE_PROVIDER_CATALOG["gemini"]["models"])
    cleaned_key = (api_key or "").strip()
    if not cleaned_key or "your_" in cleaned_key:
        return merged

    try:
        from google import genai

        client = genai.Client(api_key=cleaned_key)
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            short_id = raw_name.removeprefix("models/")
            actions = getattr(m, "supported_actions", None)
            if actions and "generateContent" not in actions:
                continue
            if is_modern_free_gemini_model(short_id) and short_id not in merged:
                merged[short_id] = f"{short_id} (Free Tier — Auto-Detected)"
    except Exception:
        pass

    return merged


def detect_provider_from_key(api_key: str) -> str | None:
    """Infer provider automatically from API key prefix when user pastes a key."""
    cleaned = (api_key or "").strip()
    if cleaned.startswith("gsk_"):
        return "groq"
    if cleaned.startswith("sk-or-"):
        return "openrouter"
    if cleaned.startswith("AIza"):
        return "gemini"
    return None


def _extract_str(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            b.get("text", "") if isinstance(b, dict) else str(b)
            for b in content
        ]
        return "\n".join(p for p in parts if p).strip()
    return str(content or "")


# ==============================================================================
# 1. Resilient Google Gemini Free-Tier Model (Auto-Failover on 503 / 429)
# ==============================================================================

class ResilientGeminiChatModel(BaseChatModel):
    """
    Wraps `ChatGoogleGenerativeAI` with automatic failover across active Free-Tier
    Gemini 3.x Flash / Flash-Lite models whenever Google returns temporary `503`
    high-demand or `429` rate-limit errors.
    """

    api_key: str
    primary_model: str = "gemini-3.8-flash"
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
        ordered = [self.primary_model]
        # If an elemental model (e.g. gemini-4-hydrogen / gemini-4-neon) is served under `-preview`, try it next
        if not self.primary_model.endswith(("-preview", "-latest")):
            ordered.append(f"{self.primary_model}-preview")
        for fallback in GEMINI_FREE_FALLBACK_ORDER:
            if fallback not in ordered:
                ordered.append(fallback)
        return ordered

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_exc: Exception | None = None
        candidates = self._candidate_models()

        for idx, model_id in enumerate(candidates):
            try:
                client = ChatGoogleGenerativeAI(
                    model=model_id,
                    google_api_key=self.api_key,
                    temperature=self.temperature,
                    max_retries=1,
                )
                runner = client.bind_tools(self.bound_tools) if self.bound_tools else client
                ai_msg: AIMessage = runner.invoke(messages)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).upper()
                if any(tok in err_str for tok in ("API_KEY_INVALID", "PERMISSION_DENIED", "UNAUTHENTICATED")):
                    raise
                if idx < len(candidates) - 1:
                    time.sleep(0.4)
                    continue

        raise RuntimeError(
            f"All free-tier Gemini endpoints experienced temporary congestion. Last error: {last_exc}"
        ) from last_exc


# ==============================================================================
# 2. Zero-Dependency OpenAI-Compatible Free-Tier Model (Groq & OpenRouter)
# ==============================================================================

class OpenAICompatibleFreeChatModel(BaseChatModel):
    """
    Lightweight `BaseChatModel` using `requests` for Groq Cloud and OpenRouter
    free-tier endpoints, supporting full multi-turn tool calling (`bind_tools`)
    and automatic fallback across free models on the same provider.
    """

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
        payload_msgs: list[dict[str, Any]] = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                payload_msgs.append({"role": "system", "content": _extract_str(msg.content)})
            elif isinstance(msg, HumanMessage):
                payload_msgs.append({"role": "user", "content": _extract_str(msg.content)})
            elif isinstance(msg, AIMessage):
                tool_calls = getattr(msg, "tool_calls", None) or []
                if tool_calls:
                    payload_msgs.append(
                        {
                            "role": "assistant",
                            "content": _extract_str(msg.content) or "",
                            "tool_calls": [
                                {
                                    "id": tc.get("id", f"call_{i}"),
                                    "type": "function",
                                    "function": {
                                        "name": tc.get("name", ""),
                                        "arguments": json.dumps(tc.get("args", {})),
                                    },
                                }
                                for i, tc in enumerate(tool_calls)
                            ],
                        }
                    )
                else:
                    payload_msgs.append({"role": "assistant", "content": _extract_str(msg.content)})
            elif isinstance(msg, ToolMessage):
                payload_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id,
                        "name": msg.name or "tool",
                        "content": _extract_str(msg.content),
                    }
                )
        return payload_msgs

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        candidates = [self.primary_model, *[m for m in self.fallback_models if m != self.primary_model]]
        serialized_msgs = self._serialize_messages(messages)
        openai_tools = [convert_to_openai_tool(t) for t in self.bound_tools] if self.bound_tools else []

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/kimister12/Langgraph-Research-agent-test"
            headers["X-Title"] = "LangGraph Research Assistant"

        last_error: Exception | None = None
        for idx, model_id in enumerate(candidates):
            body: dict[str, Any] = {
                "model": model_id,
                "messages": serialized_msgs,
                "temperature": self.temperature,
            }
            if openai_tools:
                body["tools"] = openai_tools
                body["tool_choice"] = "auto"

            try:
                resp = requests.post(self.base_url, headers=headers, json=body, timeout=45)
                if resp.status_code in {401, 403}:
                    raise ValueError(f"Authentication failed ({resp.status_code}) for {self.provider}: {resp.text}")
                if resp.status_code in {429, 500, 502, 503, 504} and idx < len(candidates) - 1:
                    last_error = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:250]}")
                    time.sleep(0.5)
                    continue
                resp.raise_for_status()
                data = resp.json()

                choice_msg = data["choices"][0]["message"]
                content = choice_msg.get("content") or ""
                raw_tcs = choice_msg.get("tool_calls") or []

                parsed_tcs: list[dict[str, Any]] = []
                for i, rtc in enumerate(raw_tcs):
                    fn = rtc.get("function", {})
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        args_dict = {}
                    parsed_tcs.append(
                        {
                            "name": fn.get("name", ""),
                            "args": args_dict,
                            "id": rtc.get("id", f"call_{i}"),
                        }
                    )

                ai_message = AIMessage(content=content, tool_calls=parsed_tcs)
                return ChatResult(generations=[ChatGeneration(message=ai_message)])
            except ValueError:
                raise
            except Exception as exc:
                last_error = exc
                if idx < len(candidates) - 1:
                    time.sleep(0.4)
                    continue

        raise RuntimeError(f"{self.provider.title()} API call failed: {last_error}") from last_error
