"""
Interactive Streamlit Web Application for the LangGraph Research Assistant Agent.

Features:
- All modern Free-Tier Google Gemini 3.x models (outdated 1.x/2.x removed) +
  additional 100% Free-Tier models via Groq Cloud & OpenRouter (`:free`)
- Hot-reload module guard so Streamlit Cloud deployments never hit stale `sys.modules`
- Real-time LangGraph node streaming (`planner` -> `researcher` <-> `execute_tools` -> `responder`)
- Durable multi-turn conversation threads backed by SQLite (`SqliteSaver`)
- One-click Fault Injection toggle to demonstrate graceful error handling live
"""

from __future__ import annotations

import importlib
import os
import sys
import uuid
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

# ==============================================================================
# Streamlit Cloud Hot-Reload Guard: Refresh `sys.modules` when `src/*` updates
# ==============================================================================
import src.config as _cfg_mod

if getattr(_cfg_mod, "__CONFIG_SCHEMA_VERSION__", 0) != 5:
    for _mod_name in (
        "src.llm_providers",
        "src.config",
        "src.state",
        "src.tools",
        "src.nodes",
        "src.graph",
    ):
        if _mod_name in sys.modules:
            importlib.reload(sys.modules[_mod_name])

from src.config import KNOWLEDGE_BASE_DIR, load_config
from src.graph import build_research_graph, list_saved_threads
from src.llm_providers import (
    FREE_PROVIDER_CATALOG,
    detect_provider_from_key,
    discover_modern_free_gemini_models,
)
from src.nodes import extract_text_content
from src.tools import get_simulate_web_error, set_simulate_web_error

st.set_page_config(
    page_title="LangGraph Research Assistant",
    page_icon="🔬",
    layout="wide",
)

# ==============================================================================
# Session State Initialization
# ==============================================================================

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "session-main"

if "known_threads" not in st.session_state:
    st.session_state.known_threads = ["session-main"]

if "turn_traces" not in st.session_state:
    st.session_state.turn_traces = {}

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_gemini_free_models(api_key: str) -> dict[str, str]:
    """Return modern non-deprecated Free-Tier Gemini 3.x+ models."""
    return discover_modern_free_gemini_models(api_key)


# ==============================================================================
# Sidebar: Free-Tier Model Selector, SQLite Threads & Fault Injection
# ==============================================================================

base_cfg = load_config()
provider_keys = list(FREE_PROVIDER_CATALOG.keys())
current_prov = getattr(base_cfg, "provider", "gemini")

with st.sidebar:
    st.title("⚙️ Agent Controls")
    st.caption("Modern Free-Tier Models (Outdated 1.x/2.x Removed)")

    default_prov_idx = provider_keys.index(current_prov) if current_prov in provider_keys else 0
    selected_provider = st.selectbox(
        "Free AI Provider",
        options=provider_keys,
        index=default_prov_idx,
        format_func=lambda k: FREE_PROVIDER_CATALOG[k]["label"],
        help="Google Gemini 3.x Free Tier is default; Groq & OpenRouter free tiers are also built in.",
    )

    prov_meta = FREE_PROVIDER_CATALOG[selected_provider]
    env_default_key = os.getenv(prov_meta["env_var"], "").strip()
    if "your_" in env_default_key:
        env_default_key = ""

    st.caption(f"🔑 Get free key: [{prov_meta['env_var']}]({prov_meta['key_url']})")

    api_key_input = st.text_input(
        f"{prov_meta['env_var']} ({prov_meta['key_hint']})",
        value=env_default_key,
        type="password",
        help=f"Loaded from `.env` if set, or paste your free key from {prov_meta['key_url']}.",
    )

    inferred_prov = detect_provider_from_key(api_key_input)
    effective_provider = inferred_prov or selected_provider
    if inferred_prov and inferred_prov != selected_provider:
        st.info(
            f"Detected `{FREE_PROVIDER_CATALOG[inferred_prov]['label']}` key — "
            f"switched provider automatically."
        )
    effective_meta = FREE_PROVIDER_CATALOG[effective_provider]

    if effective_provider == "gemini":
        models_map = get_cached_gemini_free_models(api_key_input)
    else:
        models_map = effective_meta["models"]

    model_ids = list(models_map.keys())
    model_choice = st.selectbox(
        "Free Model",
        options=model_ids,
        index=0,
        format_func=lambda mid: models_map.get(mid, mid),
        help=(
            "Shows all active modern Free-Tier Gemini 3.x models (plus automatic "
            "failover to Flash-Lite if Google has a temporary 503 spike)."
        ),
    )

    max_iter = st.slider(
        "Max Tool Iterations per Turn",
        min_value=1,
        max_value=5,
        value=getattr(base_cfg, "max_iterations", 3),
        help="Upper bound on `researcher <-> execute_tools` cycles to prevent runaway loops.",
    )

    st.divider()
    st.subheader("💾 Persistent Threads (SQLite)")

    db_threads = list_saved_threads(base_cfg.checkpoint_db_path)
    db_threads_set = set(db_threads)

    # Merge SQLite-persisted threads + all threads created in this browser session
    for tid in [st.session_state.thread_id, *db_threads]:
        if tid and tid not in st.session_state.known_threads:
            st.session_state.known_threads.append(tid)

    all_threads: list[str] = list(st.session_state.known_threads)

    col_new, col_custom = st.columns(2)
    with col_new:
        if st.button("➕ New Thread", use_container_width=True):
            new_tid = f"session-{uuid.uuid4().hex[:6]}"
            st.session_state.known_threads.insert(0, new_tid)
            st.session_state.thread_id = new_tid
            st.rerun()
    with col_custom:
        if st.button("🔄 Refresh DB", use_container_width=True):
            st.rerun()

    selected_thread = st.selectbox(
        "Active Conversation Thread",
        options=all_threads,
        index=all_threads.index(st.session_state.thread_id),
        format_func=lambda tid: f"💬 {tid} (Saved)" if tid in db_threads_set else f"🆕 {tid}",
        help="Switch freely between new and SQLite-persisted conversation threads.",
    )
    if selected_thread != st.session_state.thread_id:
        st.session_state.thread_id = selected_thread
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
    kb_files = sorted(
        [p.name for p in KNOWLEDGE_BASE_DIR.glob("*.md")]
        + [p.name for p in KNOWLEDGE_BASE_DIR.glob("*.txt")]
    )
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
    provider_override=effective_provider,
    api_key_override=api_key_input,
    model_override=model_choice,
    max_iterations_override=max_iter,
)


@st.cache_resource(show_spinner=False)
def get_cached_graph_v3(provider: str, api_key: str, model_name: str, db_path_str: str):
    """Compile and cache the LangGraph state machine with SQLite persistence."""
    cfg = load_config(
        provider_override=provider,
        api_key_override=api_key,
        model_override=model_name,
    )
    return build_research_graph(config=cfg)


# ==============================================================================
# Main Header & Quick Demo Scenarios
# ==============================================================================

st.title("🔬 Research Assistant Agent")
st.markdown(
    "**LangGraph Multi-Node Architecture:** `Planner` ➔ `Researcher` ⇄ `Resilient Tool Executor` ➔ `Grounded Responder`  \n"
    f"**Active Thread:** `{st.session_state.thread_id}` &nbsp;|&nbsp; "
    f"**Model:** `{active_config.model_name}` &nbsp;|&nbsp; "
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

effective_api_key = getattr(active_config, "api_key", "")
if not effective_api_key or "your_" in effective_api_key:
    st.info(
        f"🔑 **Setup Required:** Enter your free **{effective_meta['label']}** key in the left sidebar "
        f"(get one free at {effective_meta['key_url']}) to start chatting with the Research Assistant."
    )
    st.stop()

graph = get_cached_graph_v3(
    active_config.provider,
    effective_api_key,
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
