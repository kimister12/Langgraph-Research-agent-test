"""
LangGraph Workflow Assembly and Persistent Checkpointing.

Builds and compiles the stateful Research Assistant `StateGraph`, wiring together:
- 4 specialized nodes (`planner`, `researcher`, `execute_tools`, `responder`)
- 2 conditional routing edges (`route_after_planner`, `route_after_researcher`)
- Cyclic multi-step tool loop (`execute_tools` -> `researcher`)
- Durable SQLite checkpointing (`SqliteSaver`) for multi-turn state persistence
  across both turns and process restarts.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.config import AgentConfig, load_config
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


def create_gemini_llm(config: AgentConfig) -> ChatGoogleGenerativeAI:
    """Instantiate Google Gemini chat model with validated configuration."""
    if not config.google_api_key or config.google_api_key == "your_google_gemini_api_key_here":
        raise ValueError(
            "Missing `GOOGLE_API_KEY`. Please set your Google Gemini API key in `.env` "
            "or enter it in the Streamlit sidebar (get a free key at https://aistudio.google.com/app/apikey)."
        )

    return ChatGoogleGenerativeAI(
        model=config.model_name,
        google_api_key=config.google_api_key,
        temperature=config.temperature,
        max_retries=2,
    )


def create_sqlite_checkpointer(db_path: Path) -> SqliteSaver:
    """
    Create a thread-safe SQLite checkpointer for durable multi-turn persistence.
    `check_same_thread=False` allows safe reuse across Streamlit reruns.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn)


def list_saved_threads(db_path: Path) -> list[str]:
    """Query existing conversation `thread_id`s stored in the SQLite checkpoint DB."""
    if not db_path.exists():
        return []
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.execute(
            "SELECT DISTINCT thread_id FROM checkpoints ORDER BY rowid DESC"
        )
        threads = [row[0] for row in cursor.fetchall() if row and row[0]]
        conn.close()
        return threads
    except sqlite3.Error:
        return []


def build_research_graph(
    llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    config: AgentConfig | None = None,
    use_memory_checkpointer: bool = False,
) -> CompiledStateGraph:
    """
    Construct and compile the LangGraph Research Assistant state machine.

    Graph Topology:
        START -> planner
        planner --(conditional)--> researcher | responder
        researcher --(conditional)--> execute_tools | responder
        execute_tools -> researcher
        responder -> END
    """
    resolved_config = config or load_config()
    active_llm = llm or create_gemini_llm(resolved_config)

    if checkpointer is not None:
        active_checkpointer = checkpointer
    elif use_memory_checkpointer:
        active_checkpointer = MemorySaver()
    else:
        active_checkpointer = create_sqlite_checkpointer(resolved_config.checkpoint_db_path)

    workflow = StateGraph(ResearchState)

    # Register the 4 distinct functional nodes
    workflow.add_node("planner", make_planner_node(active_llm))
    workflow.add_node("researcher", make_researcher_node(active_llm))
    workflow.add_node("execute_tools", execute_tools_node)
    workflow.add_node("responder", make_responder_node(active_llm))

    # Wire entry point
    workflow.add_edge(START, "planner")

    # Conditional Edge 1: Plan-based fast-path vs external research
    workflow.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "researcher": "researcher",
            "responder": "responder",
        },
    )

    # Conditional Edge 2: Iterative tool loop vs final synthesis
    workflow.add_conditional_edges(
        "researcher",
        route_after_researcher,
        {
            "execute_tools": "execute_tools",
            "responder": "responder",
        },
    )

    # Cyclic feedback loop from tool execution back to researcher reasoning
    workflow.add_edge("execute_tools", "researcher")

    # Terminal edge
    workflow.add_edge("responder", END)

    return workflow.compile(checkpointer=active_checkpointer)


def run_research_turn(
    graph: CompiledStateGraph,
    user_input: str,
    thread_id: str = "default-session",
    max_iterations: int = 3,
) -> dict[str, Any]:
    """
    Execute a single conversational turn on `graph` under `thread_id` and return
    a clean dictionary with the answer, sources, plan, trace, and any handled errors.
    """
    run_config = {"configurable": {"thread_id": thread_id}}
    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "max_iterations": max_iterations,
        },
        config=run_config,
    )

    messages = final_state.get("messages", [])
    answer = ""
    if messages:
        answer = extract_text_content(messages[-1].content)

    return {
        "thread_id": thread_id,
        "answer": answer,
        "sources": final_state.get("sources", []),
        "research_plan": final_state.get("research_plan", {}),
        "execution_trace": final_state.get("execution_trace", []),
        "errors": final_state.get("errors", []),
        "total_messages": len(messages),
    }
