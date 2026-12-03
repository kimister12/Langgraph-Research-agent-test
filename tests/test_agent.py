"""
Unit and integration tests for the Research Assistant Agent.
Uses a lightweight fake LLM so all tests run fast and offline without API keys.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.graph import build_research_graph, create_sqlite_checkpointer, list_saved_threads, run_research_turn
from src.state import merge_sources
from src.tools import retrieve_local_documents, set_simulate_web_error


class FakeResearchLLM(BaseChatModel):
    """Simple mock chat model used to test graph routing, tools, and SQLite state."""

    bound_tools: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "fake-research-llm"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeResearchLLM":
        return FakeResearchLLM(bound_tools=[getattr(t, "name", str(t)) for t in tools])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        sys_text = messages[0].content if messages and isinstance(messages[0], SystemMessage) else ""

        # Planner step
        if not self.bound_tools and "Strategic Research Planner" in sys_text:
            user_text = messages[-1].content.lower() if messages else ""
            if "summarize our previous findings" in user_text:
                plan = {
                    "needs_external_research": False,
                    "reasoning": "Can answer directly from previous turns.",
                    "sub_queries": [],
                    "recommended_tools": [],
                }
            else:
                plan = {
                    "needs_external_research": True,
                    "reasoning": "Need to search local docs and web.",
                    "sub_queries": ["Malaysia enterprise AI NAIO PDPA", "LangGraph workflows"],
                    "recommended_tools": ["retrieve_local_documents", "web_search"],
                }
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(plan)))])

        # Researcher step (has tools attached)
        if self.bound_tools:
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            if not tool_msgs:
                if "simulate_outage_test" in messages[-1].content.lower():
                    call = {"name": "web_search", "args": {"query": "Malaysia AI NAIO"}, "id": "call_web_1"}
                else:
                    call = {
                        "name": "retrieve_local_documents",
                        "args": {"query": "Malaysia NAIO enterprise AI LangGraph", "top_k": 2},
                        "id": "call_kb_1",
                    }
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])

            # If web_search failed, pivot to retrieve_local_documents
            last_tool = json.loads(tool_msgs[-1].content)
            if last_tool.get("status") == "error" and len(tool_msgs) == 1:
                fallback_call = {
                    "name": "retrieve_local_documents",
                    "args": {"query": "Malaysia National AI Office NAIO PDPA", "top_k": 2},
                    "id": "call_kb_fallback",
                }
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[fallback_call]))])

            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="RESEARCH_COMPLETE"))])

        # Responder step
        if "VERIFIED SOURCE CATALOGUE" in sys_text:
            answer = (
                "## Research Findings\n"
                "Malaysia set up the National AI Office (NAIO) to guide enterprise AI adoption "
                "with PDPA rules [1]. LangGraph uses stateful graphs for multi-step workflows [2].\n\n"
                "### Sources\n"
                "- `[1]` **Malaysia and ASEAN Enterprise AI Ecosystem Briefing** (*Local Knowledge Base*)\n"
                "- `[2]` **Agentic AI Architectures and LangGraph Design Patterns** (*Local Knowledge Base*)"
            )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="OK"))])


@pytest.fixture(autouse=True)
def reset_error_toggle():
    """Always reset the simulated outage toggle before and after each test."""
    set_simulate_web_error(False)
    yield
    set_simulate_web_error(False)


def test_local_document_retriever_returns_ranked_citations():
    """Local BM25 search should find relevant sections in knowledge_base/."""
    raw = retrieve_local_documents.invoke({"query": "Malaysia National AI Office NAIO PDPA", "top_k": 2})
    data = json.loads(raw)

    assert data["tool"] == "retrieve_local_documents"
    assert data["result_count"] >= 1
    top = data["results"][0]
    assert "Malaysia" in top["title"] or "NAIO" in top["snippet"]
    assert top["url"].startswith("knowledge_base/")


def test_merge_sources_deduplicates_and_preserves_ids():
    """merge_sources should avoid duplicate URLs and keep citation IDs stable."""
    turn_1 = [
        {"title": "Doc A", "url": "https://example.com/a", "snippet": "short", "source_type": "Web"},
        {"title": "Doc B", "url": "knowledge_base/doc_b.md#Intro", "snippet": "text", "source_type": "KB"},
    ]
    merged_1 = merge_sources([], turn_1)
    assert [s["citation_id"] for s in merged_1] == [1, 2]

    turn_2 = [
        {"title": "Doc A", "url": "HTTPS://EXAMPLE.COM/A", "snippet": "longer updated snippet", "source_type": "Web"},
        {"title": "Doc C", "url": "https://arxiv.org/abs/2210.03629", "snippet": "ReAct", "source_type": "ArXiv"},
    ]
    merged_2 = merge_sources(merged_1, turn_2)

    assert len(merged_2) == 3
    assert [s["citation_id"] for s in merged_2] == [1, 2, 3]
    assert merged_2[0]["snippet"] == "longer updated snippet"
    assert merged_2[2]["title"] == "Doc C"


def test_multi_turn_sqlite_persistence_and_conditional_fast_path(tmp_path: Path):
    """State should persist in SQLite across separate graph instances and turns."""
    db_file = tmp_path / "test_state.sqlite"
    fake_llm = FakeResearchLLM()

    # Turn 1: runs full planner -> researcher -> execute_tools -> responder flow
    g1 = build_research_graph(llm=fake_llm, checkpointer=create_sqlite_checkpointer(db_file))
    res_1 = run_research_turn(g1, "Explain Malaysia enterprise AI trends and LangGraph.", thread_id="thread-1")

    assert "[1]" in res_1["answer"]
    assert len(res_1["sources"]) >= 1
    nodes_t1 = [s["node"] for s in res_1["execution_trace"]]
    assert {"planner", "researcher", "execute_tools", "responder"}.issubset(nodes_t1)
    assert "thread-1" in list_saved_threads(db_file)

    # Turn 2: new graph instance reading from the same SQLite file skips straight to responder
    g2 = build_research_graph(llm=fake_llm, checkpointer=create_sqlite_checkpointer(db_file))
    res_2 = run_research_turn(g2, "Summarize our previous findings into bullet points.", thread_id="thread-1")

    assert [s["node"] for s in res_2["execution_trace"]] == ["planner", "responder"]
    assert len(res_2["sources"]) == len(res_1["sources"])
    assert res_2["total_messages"] > res_1["total_messages"]


def test_graceful_tool_error_handling_and_fallback_recovery():
    """When web_search times out, the agent should log the error and pivot to local docs."""
    set_simulate_web_error(True)
    graph = build_research_graph(llm=FakeResearchLLM(), use_memory_checkpointer=True)

    res = run_research_turn(graph, "SIMULATE_OUTAGE_TEST: Malaysia NAIO", thread_id="err-thread")

    assert len(res["errors"]) == 1
    assert "GatewayTimeoutError" in res["errors"][0]
    assert len(res["sources"]) >= 1
    assert "### Sources" in res["answer"]


def test_empty_input_handled_gracefully():
    """Whitespace-only input should skip tools and politely ask for a topic."""
    graph = build_research_graph(llm=FakeResearchLLM(), use_memory_checkpointer=True)
    res = run_research_turn(graph, "   ", thread_id="empty-thread")

    assert [s["node"] for s in res["execution_trace"]] == ["planner", "responder"]
    assert "Please enter a research topic" in res["answer"]


def test_curated_free_models_have_no_outdated_models():
    """Ensure Gemini 4 Hydrogen/Neon are included and old 1.x/2.x models are filtered out."""
    from src.llm_providers import (
        FREE_PROVIDER_CATALOG,
        detect_provider_from_key,
        is_modern_free_gemini_model,
    )

    gemini_ids = list(FREE_PROVIDER_CATALOG["gemini"]["models"].keys())
    assert "gemini-4-hydrogen" in gemini_ids
    assert "gemini-4-neon" in gemini_ids
    assert is_modern_free_gemini_model("gemini-4-hydrogen")
    assert is_modern_free_gemini_model("gemini-4-neon")
    assert not is_modern_free_gemini_model("gemini-2.5-flash")
    for mid in gemini_ids:
        assert not mid.startswith(("gemini-1.", "gemini-2."))

    assert "groq" in FREE_PROVIDER_CATALOG
    assert "openrouter" in FREE_PROVIDER_CATALOG
    assert detect_provider_from_key("AIzaSyDummyKey") == "gemini"
    assert detect_provider_from_key("gsk_DummyKey") == "groq"
    assert detect_provider_from_key("sk-or-v1-DummyKey") == "openrouter"
