"""
Interactive Streamlit Web Application for the SuDu AI LangGraph Research Agent.

Features:
- Real-time LangGraph node streaming (`planner` -> `researcher` <-> `execute_tools` -> `responder`)
- Durable multi-turn conversation threads backed by SQLite (`SqliteSaver`)
- Interactive citation cards & execution trace inspector
- One-click Fault Injection toggle to demonstrate graceful error handling live
- Custom `.md` / `.txt` document upload into `knowledge_base/`
"""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.config import KNOWLEDGE_BASE_DIR, load_config
from src.graph import build_research_graph, list_saved_threads
from src.nodes import extract_text_content
from src.tools import get_simulate_web_error, set_simulate_web_error

st.set_page_config(
    page_title="SuDu AI — LangGraph Research Assistant",
    page_icon="🔬",
    layout="wide",
)

# ==============================================================================
# Session State Initialization
# ==============================================================================

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "session-main"

if "turn_traces" not in st.session_state:
    # Keyed by (thread_id, message_index) -> dict with trace, plan, errors
    st.session_state.turn_traces = {}

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ==============================================================================
# Sidebar: Configuration, Thread Persistence & Fault Injection
# ==============================================================================

@st.cache_data(ttl=600, show_spinner=False)
def get_available_gemini_models(api_key: str) -> list[str]:
    """
    Dynamically query Google's Gemini API for chat/tool-capable models available
    on the user's API key, keeping `gemini-3.8-flash` first as recommended default.
    """
    defaults = ["gemini-3.8-flash", "gemini-3.1-pro", "gemini-3.1-flash-lite"]
    if not api_key or api_key == "your_google_gemini_api_key_here":
        return defaults

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        excluded_terms = ("tts", "embedding", "imagen", "veo", "audio", "live", "aqa", "robotics")
        discovered: list[str] = []
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            short_name = raw_name.removeprefix("models/")
            if not short_name.startswith("gemini-"):
                continue
            if any(term in short_name.lower() for term in excluded_terms):
                continue
            actions = getattr(m, "supported_actions", None)
            if actions and "generateContent" not in actions:
                continue
            discovered.append(short_name)

        if discovered:
            discovered = sorted(set(discovered), reverse=True)
            if "gemini-3.8-flash" in discovered:
                discovered.remove("gemini-3.8-flash")
                return ["gemini-3.8-flash", *discovered]
            return discovered
    except Exception:
        pass

    return defaults


base_cfg = load_config()

with st.sidebar:
    st.title("⚙️ Agent Controls")
    st.caption("LangGraph Stateful Research Workflow")

    api_key_input = st.text_input(
        "Google Gemini API Key",
        value=base_cfg.google_api_key if base_cfg.google_api_key != "your_google_gemini_api_key_here" else "",
        type="password",
        help="Loaded automatically from `.env` if set, or paste your Google AI Studio key here.",
    )

    available_models = [*get_available_gemini_models(api_key_input), "Custom model ID..."]
    selected_option = st.selectbox(
        "Gemini Model",
        options=available_models,
        index=0,
        help="Auto-discovers Gemini 3.x models enabled on your API key (`gemini-3.8-flash` recommended).",
    )
    if selected_option == "Custom model ID...":
        model_choice = st.text_input("Enter Custom Gemini Model ID", value="gemini-3.8-flash").strip()
    else:
        model_choice = selected_option

    max_iter = st.slider(
        "Max Tool Iterations per Turn",
        min_value=1,
        max_value=5,
        value=base_cfg.max_iterations,
        help="Upper bound on `researcher <-> execute_tools` cycles to prevent runaway loops.",
    )

    st.divider()
    st.subheader("💾 Persistent Threads (SQLite)")

    saved_threads = list_saved_threads(base_cfg.checkpoint_db_path)
    if st.session_state.thread_id not in saved_threads:
        saved_threads = [st.session_state.thread_id, *saved_threads]

    selected_thread = st.selectbox(
        "Active Conversation Thread",
        options=saved_threads,
        index=saved_threads.index(st.session_state.thread_id),
        help="Switch between SQLite-persisted threads to verify multi-turn state retention.",
    )
    if selected_thread != st.session_state.thread_id:
        st.session_state.thread_id = selected_thread
        st.rerun()

    col_new, col_custom = st.columns(2)
    with col_new:
        if st.button("➕ New Thread", use_container_width=True):
            st.session_state.thread_id = f"session-{uuid.uuid4().hex[:6]}"
            st.rerun()
    with col_custom:
        if st.button("🔄 Refresh DB", use_container_width=True):
            st.rerun()

    st.divider()
    st.subheader("🛡️ Resilience & Error Demo")
    sim_error = st.toggle(
        "Simulate Web Search Outage (504)",
        value=get_simulate_web_error(),
        help=(
            "Forces `web_search` to raise a GatewayTimeoutError so you can observe "
            "LangGraph catch the failure gracefully and pivot to local docs & ArXiv."
        ),
    )
    set_simulate_web_error(sim_error)
    if sim_error:
        st.warning("Fault injection active: `web_search` will simulate an HTTP 504 timeout.")

    st.divider()
    st.subheader("📂 Local Knowledge Base")
    kb_files = sorted([p.name for p in KNOWLEDGE_BASE_DIR.glob("*.md")] + [p.name for p in KNOWLEDGE_BASE_DIR.glob("*.txt")])
    st.caption(f"{len(kb_files)} indexed document(s) in `knowledge_base/`")
    with st.expander("View / Upload Documents"):
        for fname in kb_files:
            st.markdown(f"- `{fname}`")
        uploaded = st.file_uploader("Add `.md` or `.txt` file", type=["md", "txt"])
        if uploaded is not None:
            dest = KNOWLEDGE_BASE_DIR / uploaded.name
            dest.write_bytes(uploaded.getvalue())
            st.success(f"Added `{uploaded.name}` to knowledge base!")


# ==============================================================================
# Build Graph Instance & Hydrate Persisted Thread State
# ==============================================================================

active_config = load_config(
    api_key_override=api_key_input,
    model_override=model_choice,
    max_iterations_override=max_iter,
)


@st.cache_resource(show_spinner=False)
def get_cached_graph(api_key: str, model_name: str, db_path_str: str):
    """Compile and cache the LangGraph state machine with SQLite persistence."""
    cfg = load_config(api_key_override=api_key, model_override=model_name)
    return build_research_graph(config=cfg)


# ==============================================================================
# Main Header & Quick Demo Scenarios
# ==============================================================================

st.title("🔬 Research Assistant Agent")
st.markdown(
    "**LangGraph Multi-Node Architecture:** `Planner` ➔ `Researcher` ⇄ `Resilient Tool Executor` ➔ `Grounded Responder`  \n"
    f"**Active Thread ID:** `{st.session_state.thread_id}` &nbsp;|&nbsp; "
    "**Tools:** `web_search` · `retrieve_local_documents` · `arxiv_paper_search`"
)

with st.expander("🗺️ View LangGraph Architecture & Demo Prompts", expanded=False):
    col_diag, col_prompts = st.columns([1.2, 1])
    with col_diag:
        st.markdown(
            """
            ```mermaid
            flowchart LR
                START((START)) --> P[Planner Node]
                P -- "needs_external_research = True" --> R[Researcher Node]
                P -- "Follow-up from Memory" --> S[Responder Node]
                R -- "tool_calls & iter < max" --> T[Resilient Tool Executor]
                T -- "ToolMessages + Sources" --> R
                R -- "Evidence Complete" --> S
                S --> END((END))
            ```
            """
        )
    with col_prompts:
        st.markdown("**One-Click Assessment Demo Queries:**")
        if st.button(
            "1️⃣ Multi-Tool Research: LangGraph vs Linear Chains + ReAct Papers",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = (
                "Compare LangGraph cyclic state graphs against linear LLM chains, "
                "and cite academic ArXiv papers on ReAct language agents."
            )
        if st.button(
            "2️⃣ Regional Brief: Malaysia Enterprise AI, NAIO & PDPA Trends",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = (
                "What are the major enterprise AI adoption trends and national governance "
                "initiatives (such as NAIO and PDPA compliance) in Malaysia?"
            )
        if st.button(
            "3️⃣ Multi-Turn Memory Test: Executive Summary Table of Previous Turn",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = (
                "Based on our conversation so far, summarize the key findings into a concise "
                "executive comparison table and suggest 3 practical takeaways."
            )

if not active_config.google_api_key or active_config.google_api_key == "your_google_gemini_api_key_here":
    st.info(
        "🔑 **Setup Required:** Enter your Google Gemini API key in the left sidebar (or add `GOOGLE_API_KEY` "
        "to `.env`) to start chatting with the LangGraph Research Assistant."
    )
    st.stop()

graph = get_cached_graph(
    active_config.google_api_key,
    active_config.model_name,
    str(active_config.checkpoint_db_path),
)
thread_config = {"configurable": {"thread_id": st.session_state.thread_id}}

# Fetch persisted state from SQLite checkpointer
snapshot = graph.get_state(thread_config)
persisted_values: dict[str, Any] = snapshot.values if snapshot and snapshot.values else {}
persisted_messages = persisted_values.get("messages", [])
persisted_sources = persisted_values.get("sources", [])

# ==============================================================================
# Render Persisted Conversation History
# ==============================================================================

for idx, msg in enumerate(persisted_messages):
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(extract_text_content(msg.content))
    elif isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
        with st.chat_message("assistant"):
            st.markdown(extract_text_content(msg.content))
            meta = st.session_state.turn_traces.get((st.session_state.thread_id, idx))
            if meta:
                with st.expander("🧭 View Turn Execution Trace & Diagnostics"):
                    if meta.get("errors"):
                        for err in meta["errors"]:
                            st.warning(f"Gracefully Handled Error: {err}")
                    for step in meta.get("trace", []):
                        badge = "✅" if step.get("status") == "ok" else "⚠️"
                        st.markdown(f"- {badge} **`{step.get('node')}`**: {step.get('summary')}")

# Show cumulative thread source bank in sidebar once hydrated
with st.sidebar:
    st.divider()
    st.subheader(f"📚 Thread Sources ({len(persisted_sources)})")
    if not persisted_sources:
        st.caption("Sources cited in this thread will appear here automatically.")
    else:
        for src in persisted_sources:
            st.markdown(
                f"**[{src.get('citation_id')}] {src.get('title')}**  \n"
                f"*{src.get('source_type')}* — `{src.get('url')}`"
            )

# ==============================================================================
# Handle New User Turn (Chat Input or Quick-Start Demo Button)
# ==============================================================================

chat_prompt = st.chat_input("Ask a research topic or follow-up question...")
user_query = st.session_state.pending_prompt or chat_prompt
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None

if user_query:
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        live_trace: list[dict[str, Any]] = []
        handled_errors: list[str] = []

        with st.status("Executing LangGraph Research Workflow...", expanded=True) as status_box:
            try:
                for event in graph.stream(
                    {
                        "messages": [HumanMessage(content=user_query)],
                        "max_iterations": active_config.max_iterations,
                    },
                    config=thread_config,
                    stream_mode="updates",
                ):
                    for node_name, node_update in event.items():
                        trace_items = node_update.get("execution_trace", [])
                        if trace_items:
                            latest = trace_items[-1]
                            live_trace.append(latest)
                            icon = "⚠️" if latest.get("status") in {"error", "warning"} else "✅"
                            st.write(f"{icon} **`{node_name}`** — {latest.get('summary', '')}")
                        if node_update.get("errors"):
                            handled_errors = list(node_update["errors"])

                status_box.update(
                    label="Research workflow complete!",
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                status_box.update(label="Execution error encountered", state="error", expanded=True)
                st.error(f"Unexpected runtime error: {exc}")
                st.stop()

        # Retrieve updated persisted state after graph completion
        updated_snapshot = graph.get_state(thread_config)
        updated_values = updated_snapshot.values if updated_snapshot else {}
        updated_messages = updated_values.get("messages", [])
        updated_sources = updated_values.get("sources", [])

        if handled_errors:
            for err in handled_errors:
                st.warning(f"🛡️ **Graceful Error Recovery:** {err}")

        if updated_messages:
            final_msg = updated_messages[-1]
            st.markdown(extract_text_content(final_msg.content))
            st.session_state.turn_traces[(st.session_state.thread_id, len(updated_messages) - 1)] = {
                "trace": live_trace,
                "errors": handled_errors,
            }

        if updated_sources:
            with st.expander(f"📚 Verified Sources in Thread ({len(updated_sources)})", expanded=False):
                for src in updated_sources:
                    st.markdown(
                        f"- **[{src.get('citation_id')}] {src.get('title')}** "
                        f"(*{src.get('source_type')}*) — `{src.get('url')}`"
                    )
