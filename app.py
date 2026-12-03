"""
Streamlit web interface for the LangGraph Research Assistant.
"""

from __future__ import annotations

import importlib
import os
import sys
import uuid
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

# Reload src modules if Streamlit Cloud kept older copies cached in memory
import src.config as _cfg_mod

if getattr(_cfg_mod, "__CONFIG_SCHEMA_VERSION__", 0) != 6:
    for _mod in (
        "src.llm_providers",
        "src.config",
        "src.state",
        "src.tools",
        "src.nodes",
        "src.graph",
    ):
        if _mod in sys.modules:
            importlib.reload(sys.modules[_mod])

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

# Session state defaults
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "session-main"

if "known_threads" not in st.session_state:
    st.session_state.known_threads = ["session-main"]

if "turn_traces" not in st.session_state:
    st.session_state.turn_traces = {}

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


@st.cache_data(ttl=600, show_spinner=False)
def get_gemini_models(api_key: str) -> dict[str, str]:
    """Get available free-tier Gemini models for the sidebar dropdown."""
    return discover_modern_free_gemini_models(api_key)


# --- Sidebar Controls ---

base_cfg = load_config()
providers = list(FREE_PROVIDER_CATALOG.keys())
saved_provider = getattr(base_cfg, "provider", "gemini")

with st.sidebar:
    st.title("⚙️ Settings")

    default_idx = providers.index(saved_provider) if saved_provider in providers else 0
    picked_provider = st.selectbox(
        "Free AI Provider",
        options=providers,
        index=default_idx,
        format_func=lambda k: FREE_PROVIDER_CATALOG[k]["label"],
        help="Pick any free provider (no credit card required).",
    )

    prov_info = FREE_PROVIDER_CATALOG[picked_provider]
    env_key = os.getenv(prov_info["env_var"], "").strip()
    if "your_" in env_key:
        env_key = ""

    st.caption(f"🔑 Free key: [{prov_info['env_var']}]({prov_info['key_url']})")

    api_key_input = st.text_input(
        f"{prov_info['env_var']} ({prov_info['key_hint']})",
        value=env_key,
        type="password",
        help="Loaded from .env / Secrets if set, or paste your key here.",
    )

    # Auto-switch provider if the pasted key belongs to Groq or OpenRouter
    detected = detect_provider_from_key(api_key_input)
    active_provider = detected or picked_provider
    if detected and detected != picked_provider:
        st.info(f"Detected `{FREE_PROVIDER_CATALOG[detected]['label']}` key — switched automatically.")
    active_info = FREE_PROVIDER_CATALOG[active_provider]

    models_map = (
        get_gemini_models(api_key_input)
        if active_provider == "gemini"
        else active_info["models"]
    )
    model_choice = st.selectbox(
        "Model",
        options=list(models_map.keys()),
        index=0,
        format_func=lambda mid: models_map.get(mid, mid),
        help="Free-tier models. Gemini automatically falls back to another free model if one is busy.",
    )

    max_iter = st.slider(
        "Max Tool Iterations per Turn",
        min_value=1,
        max_value=5,
        value=getattr(base_cfg, "max_iterations", 3),
        help="Maximum number of search rounds allowed per question.",
    )

    st.divider()
    st.subheader("💾 Saved Chats (SQLite)")

    db_threads = list_saved_threads(base_cfg.checkpoint_db_path)
    db_set = set(db_threads)

    # Keep both SQLite-saved threads and newly created threads in the list
    for tid in [st.session_state.thread_id, *db_threads]:
        if tid and tid not in st.session_state.known_threads:
            st.session_state.known_threads.append(tid)

    all_threads: list[str] = list(st.session_state.known_threads)

    col_new, col_refresh = st.columns(2)
    with col_new:
        if st.button("➕ New Chat", use_container_width=True):
            new_id = f"session-{uuid.uuid4().hex[:6]}"
            st.session_state.known_threads.insert(0, new_id)
            st.session_state.thread_id = new_id
            st.rerun()
    with col_refresh:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()

    picked_thread = st.selectbox(
        "Active Chat Thread",
        options=all_threads,
        index=all_threads.index(st.session_state.thread_id),
        format_func=lambda tid: f"💬 {tid} (Saved)" if tid in db_set else f"🆕 {tid}",
        help="Switch between your saved chats anytime.",
    )
    if picked_thread != st.session_state.thread_id:
        st.session_state.thread_id = picked_thread
        st.rerun()

    st.divider()
    st.subheader("🛡️ Error Handling Test")
    sim_error = st.toggle(
        "Simulate Web Search Outage (504)",
        value=get_simulate_web_error(),
        help="Forces web_search to time out so you can test how the agent recovers using backup tools.",
    )
    set_simulate_web_error(sim_error)
    if sim_error:
        st.warning("Test mode ON: web_search will simulate a 504 timeout.")

    st.divider()
    st.subheader("📂 Local Knowledge Base")
    kb_files = sorted(
        [p.name for p in KNOWLEDGE_BASE_DIR.glob("*.md")]
        + [p.name for p in KNOWLEDGE_BASE_DIR.glob("*.txt")]
    )
    st.caption(f"{len(kb_files)} local file(s) in `knowledge_base/`")
    with st.expander("View / Upload Files"):
        for fname in kb_files:
            st.markdown(f"- `{fname}`")
        uploaded = st.file_uploader("Upload `.md` or `.txt` file", type=["md", "txt"])
        if uploaded is not None:
            (KNOWLEDGE_BASE_DIR / uploaded.name).write_bytes(uploaded.getvalue())
            st.success(f"Added `{uploaded.name}`!")


# --- Build Graph & Load Chat History ---

cfg = load_config(
    provider_override=active_provider,
    api_key_override=api_key_input,
    model_override=model_choice,
    max_iterations_override=max_iter,
)


@st.cache_resource(show_spinner=False)
def get_graph(provider: str, api_key: str, model_name: str, db_path_str: str):
    """Cache the compiled LangGraph instance for the active settings."""
    run_cfg = load_config(provider_override=provider, api_key_override=api_key, model_override=model_name)
    return build_research_graph(config=run_cfg)


st.title("🔬 Research Assistant Agent")
st.caption("Ask any research question — backed by web search, academic papers, and local notes.")

api_key = getattr(cfg, "api_key", "")
if not api_key or "your_" in api_key:
    st.info(
        f"🔑 **Quick Setup:** Paste your free **{active_info['label']}** API key in the left sidebar "
        f"(get one free at {active_info['key_url']}) to start."
    )
    st.stop()

graph = get_graph(cfg.provider, api_key, cfg.model_name, str(cfg.checkpoint_db_path))
thread_cfg = {"configurable": {"thread_id": st.session_state.thread_id}}

snapshot = graph.get_state(thread_cfg)
saved_state: dict[str, Any] = snapshot.values if snapshot and snapshot.values else {}
chat_history = saved_state.get("messages", [])
saved_sources = saved_state.get("sources", [])

# Show 3 starter ideas only when the chat is empty
if not chat_history:
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Compare LangGraph vs. Linear Chains", use_container_width=True):
            st.session_state.pending_prompt = (
                "Compare LangGraph cyclic state graphs against linear LLM chains, "
                "and cite academic papers on ReAct language agents."
            )
    with c2:
        if st.button("Malaysia Enterprise AI & NAIO Brief", use_container_width=True):
            st.session_state.pending_prompt = (
                "What are the major enterprise AI adoption trends and national governance "
                "initiatives (such as NAIO and PDPA compliance) in Malaysia?"
            )
    with c3:
        if st.button("RAG & Hallucination Mitigation", use_container_width=True):
            st.session_state.pending_prompt = (
                "Explain hybrid retrieval and citation grounding strategies for reducing "
                "hallucinations in enterprise RAG systems."
            )

# Render previous messages from SQLite
for idx, msg in enumerate(chat_history):
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(extract_text_content(msg.content))
    elif isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
        with st.chat_message("assistant"):
            st.markdown(extract_text_content(msg.content))
            meta = st.session_state.turn_traces.get((st.session_state.thread_id, idx))
            if meta:
                with st.expander("🧭 View Steps Taken"):
                    for err in meta.get("errors", []):
                        st.warning(f"Handled Error: {err}")
                    for step in meta.get("trace", []):
                        icon = "✅" if step.get("status") == "ok" else "⚠️"
                        st.markdown(f"- {icon} **`{step.get('node')}`**: {step.get('summary')}")

# Show saved sources list in the sidebar
with st.sidebar:
    st.divider()
    st.subheader(f"📚 Thread Sources ({len(saved_sources)})")
    if not saved_sources:
        st.caption("Sources used in this chat will show up here.")
    else:
        for src in saved_sources:
            st.markdown(
                f"**[{src.get('citation_id')}] {src.get('title')}**  \n"
                f"*{src.get('source_type')}* — `{src.get('url')}`"
            )

# --- Handle New User Question ---

typed_prompt = st.chat_input("Ask a research topic or follow-up question...")
prompt = st.session_state.pending_prompt or typed_prompt
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        steps_log: list[dict[str, Any]] = []
        turn_errors: list[str] = []

        with st.status("Researching...", expanded=True) as status_box:
            try:
                for event in graph.stream(
                    {"messages": [HumanMessage(content=prompt)], "max_iterations": cfg.max_iterations},
                    config=thread_cfg,
                    stream_mode="updates",
                ):
                    for node_name, update in event.items():
                        traces = update.get("execution_trace", [])
                        if traces:
                            latest = traces[-1]
                            steps_log.append(latest)
                            icon = "⚠️" if latest.get("status") in {"error", "warning"} else "✅"
                            st.write(f"{icon} **`{node_name}`** — {latest.get('summary', '')}")
                        if update.get("errors"):
                            turn_errors = list(update["errors"])

                status_box.update(label="Research complete!", state="complete", expanded=False)
            except Exception as exc:
                status_box.update(label="Something went wrong", state="error", expanded=True)
                st.error(f"Error: {exc}")
                st.stop()

        # Reload updated chat state from SQLite
        latest_snap = graph.get_state(thread_cfg)
        latest_vals = latest_snap.values if latest_snap else {}
        latest_msgs = latest_vals.get("messages", [])
        latest_sources = latest_vals.get("sources", [])

        for err in turn_errors:
            st.warning(f"🛡️ **Error Handled:** {err}")

        if latest_msgs:
            st.markdown(extract_text_content(latest_msgs[-1].content))
            st.session_state.turn_traces[(st.session_state.thread_id, len(latest_msgs) - 1)] = {
                "trace": steps_log,
                "errors": turn_errors,
            }

        if latest_sources:
            with st.expander(f"📚 Sources Used in This Chat ({len(latest_sources)})", expanded=False):
                for src in latest_sources:
                    st.markdown(
                        f"- **[{src.get('citation_id')}] {src.get('title')}** "
                        f"(*{src.get('source_type')}*) — `{src.get('url')}`"
                    )
