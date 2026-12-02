"""
Curated Free-Tier LLM Providers & Automatic 503/429 Failover Wrappers.

Eliminates deprecated/paid-only models and supports three 100% Free-Tier providers:
1. Google Gemini Free Tier (AI Studio):
   - `gemini-3.8-flash` (primary agentic Flash)
   - `gemini-3.5-flash-lite` (high-throughput / low-latency, minimal 503 spikes)
   - `gemini-flash-latest` & `gemini-flash-lite-latest` (dynamic stable aliases)
   Includes automatic failover across free Flash/Flash-Lite models whenever Google
   returns temporary `503 UNAVAILABLE` or `429` high-demand errors.
2. Groq Cloud Free Tier (`console.groq.com` — no credit card required):
   - `llama-3.3-70b-versatile`
   - `openai/gpt-oss-120b`
3. OpenRouter Free Tier (`openrouter.ai` `:free` models — no credit card required):
   - `meta-llama/llama-3.3-70b-instruct:free`
   - `qwen/qwen3-235b-a22b:free`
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
# Verified Active Free-Tier Model Catalogue (Zero Deprecated / Paid-Only Models)
# ==============================================================================

FREE_PROVIDER_CATALOG: dict[str, dict[str, Any]] = {
    "gemini": {
        "label": "Google Gemini (Free Tier — AI Studio)",
        "env_var": "GOOGLE_API_KEY",
        "key_url": "https://aistudio.google.com/app/apikey",
        "key_hint": "AIza...",
        "models": {
            "gemini-3.5-flash-lite": "gemini-3.5-flash-lite (Free — Fastest & Least 503 Congestion)",
            "gemini-3.8-flash": "gemini-3.8-flash (Free — Flagship Agentic Flash + Auto-Failover)",
            "gemini-flash-lite-latest": "gemini-flash-lite-latest (Free — Auto-Updated Flash-Lite)",
            "gemini-flash-latest": "gemini-flash-latest (Free — Auto-Updated Stable Flash)",
        },
    },
    "groq": {
        "label": "Groq Cloud (Free Tier — No Credit Card)",
        "env_var": "GROQ_API_KEY",
        "key_url": "https://console.groq.com/keys",
        "key_hint": "gsk_...",
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "models": {
            "llama-3.3-70b-versatile": "llama-3.3-70b-versatile (Free — Meta Llama 3.3 70B, Ultra-Fast)",
            "openai/gpt-oss-120b": "openai/gpt-oss-120b (Free — OpenAI GPT-OSS 120B)",
        },
    },
    "openrouter": {
        "label": "OpenRouter (:free Tier — No Credit Card)",
        "env_var": "OPENROUTER_API_KEY",
        "key_url": "https://openrouter.ai/keys",
        "key_hint": "sk-or-...",
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "models": {
            "meta-llama/llama-3.3-70b-instruct:free": "meta-llama/llama-3.3-70b-instruct:free (Free Llama 3.3 70B)",
            "qwen/qwen3-235b-a22b:free": "qwen/qwen3-235b-a22b:free (Free Qwen 3 235B)",
        },
    },
}

GEMINI_FREE_FALLBACK_ORDER: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.8-flash",
    "gemini-flash-latest",
]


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
    Gemini Flash / Flash-Lite models whenever Google returns temporary `503 UNAVAILABLE`
    (high demand) or `429` rate-limit errors.
    """

    api_key: str
    primary_model: str = "gemini-3.5-flash-lite"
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

        for idx, model_id in enumerate(self._candidate_models()):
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
                # Fail immediately on invalid API key / auth errors (do not retry bad key)
                if any(tok in err_str for tok in ("API_KEY_INVALID", "INVALID_ARGUMENT", "PERMISSION_DENIED", "UNAUTHENTICATED")):
                    raise
                # Brief pause before hopping to next less-congested free Gemini model
                if idx < len(self._candidate_models()) - 1:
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
            headers["X-Title"] = "SuDu AI LangGraph Research Assistant"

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
