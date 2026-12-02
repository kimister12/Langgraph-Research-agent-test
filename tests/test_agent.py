"""
Automated Unit & Integration Tests for the LangGraph Research Assistant Agent.

Validates every pre-task requirement deterministically without requiring live
API keys:
1. Multi-tool execution (`retrieve_local_documents` + `web_search` / `arxiv`)
2. Graph topology & conditional edges (`planner -> researcher <-> execute_tools -> responder`
   and `planner -> responder` conversational fast-path)
3. Durable multi-turn state persistence across separate graph instances using `SqliteSaver`
4. Source citation deduplication across multiple turns (`merge_sources`)
5. Graceful error handling & recovery when a primary tool (`web_search`) fails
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
from src.state import ResearchPlanSchema, merge_sources
from src.tools import retrieve_local_documents, set_simulate_web_error


# ==============================================================================
# Deterministic Mock ChatModel for Offline Graph & Persistence Verification
# ==============================================================================

class DeterministicResearchMockLLM(BaseChatModel):
    """
    Lightweight LangChain `BaseChatModel` test double supporting both
    `with_structured_output(ResearchPlanSchema)` and `bind_tools(...)`.
    """

    bound_tools: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "deterministic-research-mock"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "DeterministicResearchMockLLM":
        names = [getattr(t, "name", str(t)) for t in tools]
        return DeterministicResearchMockLLM(bound_tools=names)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        class _StructuredRunner:
            def invoke(self, messages: list[BaseMessage]) -> ResearchPlanSchema:
                user_text = messages[-1].content.lower() if messages else ""
                if "summarize our previous findings" in user_text:
                    return ResearchPlanSchema(
                        needs_external_research=False,
                        reasoning="Follow-up summary can be answered directly from persisted thread memory.",
                        sub_queries=[],
                        recommended_tools=[],
                    )
                return ResearchPlanSchema(
                    needs_external_research=True,
                    reasoning="Topic requires multi-source evidence from local knowledge base and web.",
                    sub_queries=["Malaysia enterprise AI NAIO PDPA", "Agentic AI LangGraph architectures"],
                    recommended_tools=["retrieve_local_documents", "web_search"],
                )

        return _StructuredRunner()

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        sys_text = messages[0].content if messages and isinstance(messages[0], SystemMessage) else ""

        # Case 0: Planner JSON generation (no tools bound, Strategic Research Planner prompt)
        if not self.bound_tools and "Strategic Research Planner" in sys_text:
            user_text = messages[-1].content.lower() if messages else ""
            if "summarize our previous findings" in user_text:
                plan = {
                    "needs_external_research": False,
                    "reasoning": "Follow-up summary can be answered directly from persisted thread memory.",
                    "sub_queries": [],
                    "recommended_tools": [],
                }
            else:
                plan = {
                    "needs_external_research": True,
                    "reasoning": "Topic requires multi-source evidence from local knowledge base and web.",
                    "sub_queries": ["Malaysia enterprise AI NAIO PDPA", "Agentic AI LangGraph architectures"],
                    "recommended_tools": ["retrieve_local_documents", "web_search"],
                }
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(plan)))])

        # Case 1: Researcher node invocation (tools are bound)
        if self.bound_tools:
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            # First researcher pass -> invoke tools
            if not tool_msgs:
                if "simulate_outage_test" in messages[-1].content.lower():
                    ai_msg = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "web_search",
                                "args": {"query": "Malaysia AI NAIO"},
                                "id": "call_web_1",
                            }
                        ],
                    )
                else:
                    ai_msg = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "retrieve_local_documents",
                                "args": {"query": "Malaysia NAIO enterprise AI LangGraph", "top_k": 2},
                                "id": "call_kb_1",
                            }
                        ],
                    )
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])

            # If previous tool failed with error, pivot to `retrieve_local_documents`!
            last_tool_payload = json.loads(tool_msgs[-1].content)
            if last_tool_payload.get("status") == "error" and len(tool_msgs) == 1:
                ai_msg = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "retrieve_local_documents",
                            "args": {"query": "Malaysia National AI Office NAIO PDPA", "top_k": 2},
                            "id": "call_kb_fallback",
                        }
                    ],
                )
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])

            # Otherwise research is complete -> return plain AIMessage without tool_calls
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="RESEARCH_COMPLETE"))])

        # Case 2: Responder node invocation
        if "VERIFIED SOURCE CATALOGUE" in sys_text:
            ai_msg = AIMessage(
                content=(
                    "## Research Findings\n"
                    "Malaysia established the National Artificial Intelligence Office (NAIO) to drive "
                    "enterprise AI adoption alongside PDPA governance [1]. Stateful cyclic graphs in "
                    "LangGraph enable resilient multi-step tool orchestration [2].\n\n"
                    "### Sources\n"
                    "- `[1]` **Malaysia and ASEAN Enterprise AI Ecosystem Briefing** (*Local Knowledge Base*)\n"
                    "- `[2]` **Agentic AI Architectures and LangGraph Design Patterns** (*Local Knowledge Base*)"
                )
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="OK"))])


@pytest.fixture(autouse=True)
def reset_error_toggle():
    """Ensure simulated error flag is always reset before and after each test."""
    set_simulate_web_error(False)
    yield
    set_simulate_web_error(False)


# ==============================================================================
# Test Cases
# ==============================================================================

def test_local_document_retriever_returns_ranked_citations():
    """Verify BM25 retrieval over `knowledge_base/` returns relevant sections and URIs."""
    raw = retrieve_local_documents.invoke({"query": "Malaysia National AI Office NAIO PDPA", "top_k": 2})
    payload = json.loads(raw)

    assert payload["tool"] == "retrieve_local_documents"
    assert payload["result_count"] >= 1
    top_hit = payload["results"][0]
    assert "Malaysia" in top_hit["title"] or "NAIO" in top_hit["snippet"]
    assert top_hit["url"].startswith("knowledge_base/")


def test_merge_sources_deduplicates_and_preserves_ids():
    """Verify custom `merge_sources` reducer maintains stable sequential citation IDs."""
    turn_1 = [
        {"title": "Doc A", "url": "https://example.com/a", "snippet": "short", "source_type": "Web"},
        {"title": "Doc B", "url": "knowledge_base/doc_b.md#Intro", "snippet": "text", "source_type": "KB"},
    ]
    merged_1 = merge_sources([], turn_1)
    assert [s["citation_id"] for s in merged_1] == [1, 2]

    # Turn 2 re-discovers Doc A (with longer snippet) plus brand-new Doc C
    turn_2 = [
        {"title": "Doc A", "url": "HTTPS://EXAMPLE.COM/A", "snippet": "much longer updated snippet", "source_type": "Web"},
        {"title": "Doc C", "url": "https://arxiv.org/abs/2210.03629", "snippet": "ReAct", "source_type": "ArXiv"},
    ]
    merged_2 = merge_sources(merged_1, turn_2)

    assert len(merged_2) == 3
    assert [s["citation_id"] for s in merged_2] == [1, 2, 3]
    assert merged_2[0]["snippet"] == "much longer updated snippet"
    assert merged_2[2]["title"] == "Doc C"


def test_multi_turn_sqlite_persistence_and_conditional_fast_path(tmp_path: Path):
    """
    Verify state persists across turns AND across distinct graph instances backed
    by the same SQLite database file, including conditional fast-path routing.
    """
    db_file = tmp_path / "persisted_state.sqlite"
    mock_llm = DeterministicResearchMockLLM()

    # Instance 1: Execute Turn 1 (triggers planner -> researcher -> execute_tools -> responder)
    saver_1 = create_sqlite_checkpointer(db_file)
    graph_1 = build_research_graph(llm=mock_llm, checkpointer=saver_1)
    res_1 = run_research_turn(
        graph_1,
        user_input="Explain Malaysia enterprise AI trends and LangGraph workflows.",
        thread_id="assessment-thread-1",
    )

    assert "[1]" in res_1["answer"]
    assert len(res_1["sources"]) >= 1
    visited_nodes_t1 = [step["node"] for step in res_1["execution_trace"]]
    assert "planner" in visited_nodes_t1
    assert "researcher" in visited_nodes_t1
    assert "execute_tools" in visited_nodes_t1
    assert "responder" in visited_nodes_t1

    # Verify thread is discoverable in SQLite
    assert "assessment-thread-1" in list_saved_threads(db_file)

    # Instance 2: Re-open SQLite DB from scratch and send a Turn 2 follow-up
    saver_2 = create_sqlite_checkpointer(db_file)
    graph_2 = build_research_graph(llm=mock_llm, checkpointer=saver_2)
    res_2 = run_research_turn(
        graph_2,
        user_input="Summarize our previous findings into bullet points.",
        thread_id="assessment-thread-1",
    )

    # Conditional fast-path: planner -> responder directly (no redundant tool calls!)
    visited_nodes_t2 = [step["node"] for step in res_2["execution_trace"]]
    assert visited_nodes_t2 == ["planner", "responder"]
    # Sources from Turn 1 remain intact in Turn 2 state!
    assert len(res_2["sources"]) == len(res_1["sources"])
    assert res_2["total_messages"] > res_1["total_messages"]


def test_graceful_tool_error_handling_and_fallback_recovery():
    """
    Verify that when `web_search` fails with a simulated HTTP 504 timeout:
    1. `execute_tools` catches the exception without crashing the graph.
    2. Diagnostic details are recorded in `state["errors"]`.
    3. `researcher` pivots to `retrieve_local_documents` and completes the report.
    """
    set_simulate_web_error(True)
    mock_llm = DeterministicResearchMockLLM()
    graph = build_research_graph(llm=mock_llm, use_memory_checkpointer=True)

    result = run_research_turn(
        graph,
        user_input="SIMULATE_OUTAGE_TEST: Research Malaysia NAIO initiatives.",
        thread_id="error-recovery-thread",
    )

    # Error was captured gracefully
    assert len(result["errors"]) == 1
    assert "GatewayTimeoutError" in result["errors"][0]

    # Agent successfully pivoted to backup local document retriever and gathered sources
    assert len(result["sources"]) >= 1
    assert "### Sources" in result["answer"]


def test_empty_input_handled_gracefully():
    """Verify whitespace-only input bypasses tools and prompts the user cleanly."""
    mock_llm = DeterministicResearchMockLLM()
    graph = build_research_graph(llm=mock_llm, use_memory_checkpointer=True)

    result = run_research_turn(graph, user_input="   ", thread_id="empty-input-thread")
    visited = [step["node"] for step in result["execution_trace"]]
    assert visited == ["planner", "responder"]
    assert "Please enter a research topic" in result["answer"]


def test_curated_free_models_have_no_outdated_models():
    """Verify Gemini 4 Hydrogen/Neon are present, 1.x/2.x are purged, and key detection works."""
    from src.llm_providers import (
        FREE_PROVIDER_CATALOG,
        detect_provider_from_key,
        is_modern_free_gemini_model,
    )

    gemini_models = list(FREE_PROVIDER_CATALOG["gemini"]["models"].keys())
    assert "gemini-4-hydrogen" in gemini_models
    assert "gemini-4-neon" in gemini_models
    assert is_modern_free_gemini_model("gemini-4-hydrogen")
    assert is_modern_free_gemini_model("gemini-4-neon")
    assert not is_modern_free_gemini_model("gemini-2.5-flash")
    for mid in gemini_models:
        assert not mid.startswith(("gemini-1.", "gemini-2.")), f"Outdated model found: {mid}"

    assert "groq" in FREE_PROVIDER_CATALOG
    assert "openrouter" in FREE_PROVIDER_CATALOG
    assert detect_provider_from_key("AIzaSyDummyTestKey") == "gemini"
    assert detect_provider_from_key("gsk_DummyTestKey") == "groq"
    assert detect_provider_from_key("sk-or-v1-DummyTestKey") == "openrouter"
