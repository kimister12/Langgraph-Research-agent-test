"""
Builds and compiles the LangGraph workflow with SQLite persistence.

Flow:
    START -> planner
    planner -> researcher OR responder (conditional)
    researcher -> execute_tools OR responder (conditional)
    execute_tools -> researcher
    responder -> END
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.config import AgentConfig, load_config
from src.llm_providers import (
    FREE_PROVIDER_CATALOG,
    OpenAICompatibleFreeChatModel,
    ResilientGeminiChatModel,
)
from src.nodes import (
    execute_tools_node,
    extract_text_content,
    make_planner_node,
    make_researcher_node,
    make_responder_node,
    route_after_planner,
    route_after_researcher,
)
from src.state import ResearchState


def create_free_llm(config: AgentConfig) -> BaseChatModel:
    """Create the chat model based on the chosen free-tier provider."""
    provider = config.provider if config.provider in FREE_PROVIDER_CATALOG else "gemini"
    info = FREE_PROVIDER_CATALOG[provider]

    if not config.api_key or "your_" in config.api_key:
        raise ValueError(
            f"Missing API key for {info['label']}. Add `{info['env_var']}` to `.env` "
            f"or enter your free key ({info['key_url']}) in the sidebar."
        )

    if provider == "gemini":
        return ResilientGeminiChatModel(
            api_key=config.api_key,
            primary_model=config.model_name,
            temperature=config.temperature,
        )

    fallbacks = [m for m in info["models"].keys() if m != config.model_name]
    return OpenAICompatibleFreeChatModel(
        provider=provider,
        api_key=config.api_key,
        base_url=info["base_url"],
        primary_model=config.model_name,
        fallback_models=fallbacks,
        temperature=config.temperature,
    )


def create_sqlite_checkpointer(db_path: Path) -> SqliteSaver:
    """Open a thread-safe SQLite database so chat threads stay saved across restarts."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def list_saved_threads(db_path: Path) -> list[str]:
    """Return all saved thread IDs from SQLite, newest first."""
    if not db_path.exists():
        return []
    try:
        with sqlite3.connect(str(db_path), timeout=5) as conn:
            rows = conn.execute(
                "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(rowid) DESC"
            ).fetchall()
            return [str(r[0]) for r in rows if r and r[0]]
    except sqlite3.Error:
        return []


def build_research_graph(
    llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    config: AgentConfig | None = None,
    use_memory_checkpointer: bool = False,
) -> CompiledStateGraph:
    """Connect all 4 nodes, conditional edges, and checkpointer into a compiled graph."""
    cfg = config or load_config()
    model = llm or create_free_llm(cfg)

    if checkpointer is not None:
        memory = checkpointer
    elif use_memory_checkpointer:
        memory = MemorySaver()
    else:
        memory = create_sqlite_checkpointer(cfg.checkpoint_db_path)

    graph = StateGraph(ResearchState)

    # Add nodes
    graph.add_node("planner", make_planner_node(model))
    graph.add_node("researcher", make_researcher_node(model))
    graph.add_node("execute_tools", execute_tools_node)
    graph.add_node("responder", make_responder_node(model))

    # Connect edges
    graph.add_edge(START, "planner")
    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {"researcher": "researcher", "responder": "responder"},
    )
    graph.add_conditional_edges(
        "researcher",
        route_after_researcher,
        {"execute_tools": "execute_tools", "responder": "responder"},
    )
    graph.add_edge("execute_tools", "researcher")
    graph.add_edge("responder", END)

    return graph.compile(checkpointer=memory)


def run_research_turn(
    graph: CompiledStateGraph,
    user_input: str,
    thread_id: str = "default-session",
    max_iterations: int = 3,
) -> dict[str, Any]:
    """Helper to run one user question on a thread and return the main fields."""
    run_cfg = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"messages": [HumanMessage(content=user_input)], "max_iterations": max_iterations},
        config=run_cfg,
    )

    msgs = result.get("messages", [])
    answer = extract_text_content(msgs[-1].content) if msgs else ""

    return {
        "thread_id": thread_id,
        "answer": answer,
        "sources": result.get("sources", []),
        "research_plan": result.get("research_plan", {}),
        "execution_trace": result.get("execution_trace", []),
        "errors": result.get("errors", []),
        "total_messages": len(msgs),
    }
