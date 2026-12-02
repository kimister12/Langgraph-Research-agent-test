"""
LangGraph Node Implementations and Conditional Edge Routers.

Architecture consists of 4 specialized nodes and 2 conditional edges:
1. `planner_node`: Analyzes query & multi-turn context; creates a structured plan.
   -> Conditional Edge `route_after_planner`: routes to `researcher` OR fast-paths
      directly to `responder` for conversational follow-ups.
2. `researcher_node`: Selects and parameterizes tool calls (`web_search`,
   `retrieve_local_documents`, `arxiv_paper_search`) based on plan & gathered data.
   -> Conditional Edge `route_after_researcher`: loops to `execute_tools` while
      tool calls remain within `max_iterations`, otherwise routes to `responder`.
3. `execute_tools_node`: Resiliently executes tools, catches timeouts/exceptions
   without crashing, and populates deduplicated `sources` in state.
4. `responder_node`: Synthesizes grounded findings with inline `[n]` citations and
   a formatted References section.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from src.state import ResearchPlanSchema, ResearchState, SourceRecord
from src.tools import RESEARCH_TOOLS, TOOLS_BY_NAME


def extract_text_content(content: Any) -> str:
    """
    Normalize LLM message content into a plain string.
    Handles both standard string content and Gemini 2.5 list-of-blocks format.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return str(content or "")


def _format_conversation_summary(messages: list[BaseMessage], max_turns: int = 6) -> str:
    """Extract recent user/assistant dialogue turns (excluding raw tool JSON)."""
    dialogue: list[str] = []
    for msg in messages[:-1]:  # Exclude the latest HumanMessage being planned
        if isinstance(msg, HumanMessage):
            text = extract_text_content(msg.content).strip()
            if text:
                dialogue.append(f"User: {text[:350]}")
        elif isinstance(msg, AIMessage) and not msg.tool_calls:
            text = extract_text_content(msg.content).strip()
            if text:
                dialogue.append(f"Assistant: {text[:450]}...")
    if not dialogue:
        return "No prior conversation turns in this thread."
    return "\n".join(dialogue[-max_turns:])


def _format_sources_for_prompt(sources: list[SourceRecord]) -> str:
    """Render registered state sources as a numbered reference catalogue."""
    if not sources:
        return "No verified sources collected in this thread yet."

    lines: list[str] = []
    for src in sources:
        cid = src.get("citation_id", "?")
        title = src.get("title", "Untitled")
        stype = src.get("source_type", "Source")
        url = src.get("url", "")
        snippet = src.get("snippet", "")
        lines.append(
            f"[{cid}] {title}\n"
            f"    Type: {stype} | Location: {url}\n"
            f"    Excerpt: {snippet}"
        )
    return "\n\n".join(lines)


# ==============================================================================
# Node Factories (Parameterized by ChatModel for easy testing & runtime config)
# ==============================================================================

def make_planner_node(llm: BaseChatModel) -> Callable[[ResearchState], dict[str, Any]]:
    """Create the `planner` node bound to the configured LLM."""

    def planner_node(state: ResearchState) -> dict[str, Any]:
        messages = state.get("messages", [])
        existing_sources = state.get("sources", [])
        max_iterations = state.get("max_iterations", 3)

        # Locate latest user query
        current_query = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                current_query = extract_text_content(msg.content).strip()
                break

        # Graceful validation for empty / whitespace input
        if not current_query:
            trace_entry = {
                "node": "planner",
                "status": "warning",
                "summary": "Received empty query; skipping external tool execution.",
            }
            return {
                "current_query": "",
                "iteration_count": 0,
                "max_iterations": max_iterations,
                "errors": ["Input validation warning: User query was empty."],
                "research_plan": {
                    "needs_external_research": False,
                    "reasoning": "Query is empty; ask user to provide a research topic.",
                    "sub_queries": [],
                    "recommended_tools": [],
                },
                "execution_trace": [trace_entry],
            }

        conv_summary = _format_conversation_summary(messages)
        known_source_titles = (
            ", ".join(f"[{s.get('citation_id')}] {s.get('title')}" for s in existing_sources)
            if existing_sources
            else "None"
        )

        system_prompt = (
            "You are the Strategic Research Planner for an AI Research Assistant.\n"
            "Analyze the user's latest request alongside prior conversation history and "
            "already-collected sources.\n\n"
            "Available research tools:\n"
            "1. `retrieve_local_documents`: Internal technical briefs on Agentic AI, LangGraph, "
            "Enterprise RAG, Citation Grounding, Malaysia/ASEAN AI Ecosystem (NAIO, PDPA), and LLM Cost/Latency.\n"
            "2. `web_search`: Live internet search for current industry facts, news, and general knowledge.\n"
            "3. `arxiv_paper_search`: Academic computer science & AI research preprints from ArXiv.\n\n"
            "Routing Rules:\n"
            "- Set `needs_external_research = True` whenever the user introduces a new topic, asks for "
            "new facts/comparisons/papers, or explicitly asks to search/verify information.\n"
            "- Set `needs_external_research = False` ONLY when the user asks a pure follow-up transformation "
            "of already-gathered context (e.g., 'Summarize your previous answer in 3 bullet points', "
            "'Format those findings as a markdown table', or 'What did I ask earlier?') AND sufficient "
            "sources already exist in thread state.\n"
            "- When `needs_external_research = True`, generate 1 to 3 concise, high-signal `sub_queries` "
            "and recommend at least 2 complementary tools where appropriate.\n\n"
            "Return ONLY a valid JSON object with these exact keys (no markdown commentary):\n"
            "{\n"
            '  "needs_external_research": true,\n'
            '  "reasoning": "Brief explanation",\n'
            '  "sub_queries": ["query 1", "query 2"],\n'
            '  "recommended_tools": ["retrieve_local_documents", "web_search"]\n'
            "}"
        )

        user_prompt = (
            f"Prior Conversation Summary:\n{conv_summary}\n\n"
            f"Sources Already in Thread Memory:\n{known_source_titles}\n\n"
            f"Latest User Request:\n{current_query}"
        )

        errors: list[str] = []
        try:
            raw_resp = llm.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
            raw_text = extract_text_content(raw_resp.content).strip()
            # Extract JSON block cleanly even if wrapped in ```json fences
            start_idx = raw_text.find("{")
            end_idx = raw_text.rfind("}")
            if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
                raise ValueError("Planner response did not contain a JSON object.")
            parsed_json = json.loads(raw_text[start_idx : end_idx + 1])
            plan_obj = ResearchPlanSchema.model_validate(parsed_json)
            plan_dict = plan_obj.model_dump()
        except Exception as exc:
            # Graceful fallback plan if LLM encounters an API/parsing hiccup
            errors.append(f"Planner JSON fallback triggered: {exc}")
            plan_dict = {
                "needs_external_research": True,
                "reasoning": "Defaulted to multi-source research after planner fallback.",
                "sub_queries": [current_query],
                "recommended_tools": ["retrieve_local_documents", "web_search"],
            }

        route_label = (
            "External Research Required"
            if plan_dict.get("needs_external_research", True)
            else "Direct Synthesis from Thread Memory"
        )
        trace_entry = {
            "node": "planner",
            "status": "ok" if not errors else "warning",
            "summary": f"{route_label} — {plan_dict.get('reasoning', '')}",
            "sub_queries": plan_dict.get("sub_queries", []),
            "recommended_tools": plan_dict.get("recommended_tools", []),
        }

        return {
            "current_query": current_query,
            "research_plan": plan_dict,
            "iteration_count": 0,
            "max_iterations": max_iterations,
            "errors": errors,
            "execution_trace": [trace_entry],
        }

    return planner_node


def make_researcher_node(llm: BaseChatModel) -> Callable[[ResearchState], dict[str, Any]]:
    """Create the `researcher` node capable of calling multiple research tools."""
    llm_with_tools = llm.bind_tools(RESEARCH_TOOLS)

    def researcher_node(state: ResearchState) -> dict[str, Any]:
        messages = state.get("messages", [])
        plan = state.get("research_plan", {})
        iteration = state.get("iteration_count", 0)
        max_iterations = state.get("max_iterations", 3)
        sources = state.get("sources", [])
        errors = list(state.get("errors", []))
        trace = list(state.get("execution_trace", []))

        # Hard guardrail: if we have already reached max_iterations, stop calling tools
        # and transition cleanly to `responder` without appending dangling tool_calls.
        if iteration >= max_iterations:
            trace.append(
                {
                    "node": "researcher",
                    "status": "ok",
                    "summary": (
                        f"Reached max research iterations ({iteration}/{max_iterations}); "
                        "handing off gathered evidence to Responder."
                    ),
                }
            )
            return {"execution_trace": trace}

        error_notice = (
            "\nIMPORTANT — Tool Errors Encountered Earlier This Turn:\n"
            + "\n".join(f"- {e}" for e in errors)
            + "\nDo NOT retry a failing tool identically; pivot to alternative healthy tools!"
            if errors
            else ""
        )

        system_prompt = (
            "You are the Senior Research Investigator in a LangGraph workflow.\n"
            f"Current Tool Iteration: {iteration + 1} of {max_iterations}.\n"
            f"Planned Sub-Queries: {json.dumps(plan.get('sub_queries', []))}\n"
            f"Recommended Tools: {json.dumps(plan.get('recommended_tools', []))}\n"
            f"Verified Sources Collected So Far: {len(sources)}\n"
            f"{error_notice}\n\n"
            "Instructions:\n"
            "1. If you still need evidence to thoroughly answer the user's request, invoke "
            "one or more tools (`retrieve_local_documents`, `web_search`, `arxiv_paper_search`). "
            "Prefer combining at least 2 complementary tools (e.g., local documents + web or ArXiv) "
            "on the first iteration when investigating broad or technical topics.\n"
            "2. Once you have gathered sufficient multi-source evidence from previous tool calls "
            "(or all relevant healthy tools have been queried), DO NOT call any more tools—simply "
            "respond briefly with 'RESEARCH_COMPLETE' so the Responder node can write the final cited report."
        )

        try:
            response: AIMessage = llm_with_tools.invoke(
                [SystemMessage(content=system_prompt), *messages]
            )
        except Exception as exc:
            err_msg = f"Researcher LLM call failed ({exc}); routing to responder with existing state."
            errors.append(err_msg)
            trace.append({"node": "researcher", "status": "error", "summary": err_msg})
            return {"errors": errors, "execution_trace": trace}

        tool_calls = getattr(response, "tool_calls", None) or []
        if tool_calls:
            called_names = [tc.get("name", "unknown") for tc in tool_calls]
            trace.append(
                {
                    "node": "researcher",
                    "status": "ok",
                    "summary": (
                        f"Iteration {iteration + 1}: Dispatching {len(tool_calls)} tool call(s): "
                        f"{', '.join(called_names)}"
                    ),
                    "tool_calls": [
                        {"name": tc.get("name"), "args": tc.get("args")} for tc in tool_calls
                    ],
                }
            )
            return {
                "messages": [response],
                "execution_trace": trace,
            }

        # No further tool calls needed -> do not append an extra intermediate AIMessage
        # so message history stays cleanly structured for `responder`.
        trace.append(
            {
                "node": "researcher",
                "status": "ok",
                "summary": "Evidence sufficiency confirmed; routing to Responder for grounded synthesis.",
            }
        )
        return {"execution_trace": trace}

    return researcher_node


def execute_tools_node(state: ResearchState) -> dict[str, Any]:
    """
    Resilient Tool Executor Node.

    Executes every tool call requested by the latest `AIMessage`, captures structured
    source metadata for `state["sources"]`, and catches any runtime/network exceptions
    gracefully so the agent can recover without crashing.
    """
    messages = state.get("messages", [])
    iteration = state.get("iteration_count", 0)
    errors = list(state.get("errors", []))
    trace = list(state.get("execution_trace", []))

    last_message = messages[-1] if messages else None
    tool_calls = getattr(last_message, "tool_calls", []) if isinstance(last_message, AIMessage) else []

    tool_messages: list[ToolMessage] = []
    discovered_sources: list[SourceRecord] = []

    for tc in tool_calls:
        tool_name = tc.get("name", "")
        tool_args = tc.get("args", {})
        tool_call_id = tc.get("id", f"call_{iteration}_{tool_name}")

        tool_fn = TOOLS_BY_NAME.get(tool_name)
        if tool_fn is None:
            err_text = f"Unknown tool `{tool_name}` requested by model."
            errors.append(err_text)
            fallback_payload = json.dumps(
                {
                    "tool": tool_name,
                    "status": "error",
                    "error": err_text,
                    "available_tools": list(TOOLS_BY_NAME.keys()),
                }
            )
            tool_messages.append(
                ToolMessage(content=fallback_payload, name=tool_name, tool_call_id=tool_call_id)
            )
            trace.append(
                {"node": "execute_tools", "tool": tool_name, "status": "error", "summary": err_text}
            )
            continue

        try:
            raw_output: str = tool_fn.invoke(tool_args)

            # Parse structured results to register verifiable citations in state
            parsed_count = 0
            try:
                parsed = json.loads(raw_output)
                for item in parsed.get("results", []):
                    if item.get("url"):
                        discovered_sources.append(
                            {
                                "title": item.get("title", "Untitled Source"),
                                "url": item.get("url", ""),
                                "snippet": item.get("snippet", ""),
                                "source_type": item.get("source_type", tool_name),
                            }
                        )
                        parsed_count += 1
            except json.JSONDecodeError:
                pass

            tool_messages.append(
                ToolMessage(content=raw_output, name=tool_name, tool_call_id=tool_call_id)
            )
            trace.append(
                {
                    "node": "execute_tools",
                    "tool": tool_name,
                    "args": tool_args,
                    "status": "ok",
                    "summary": f"`{tool_name}` succeeded ({parsed_count} source(s) retrieved).",
                }
            )
        except Exception as exc:
            # Graceful error capture: record diagnostic state & inform Researcher via ToolMessage
            friendly_err = f"Tool `{tool_name}` failed gracefully: {exc}"
            errors.append(friendly_err)
            error_payload = json.dumps(
                {
                    "tool": tool_name,
                    "status": "error",
                    "error": str(exc),
                    "recovery_instruction": (
                        "This tool encountered an operational error. Do NOT retry the same "
                        "failing tool; instead gather evidence from `retrieve_local_documents` "
                        "or `arxiv_paper_search`, or synthesize using already collected sources."
                    ),
                },
                indent=2,
            )
            tool_messages.append(
                ToolMessage(content=error_payload, name=tool_name, tool_call_id=tool_call_id)
            )
            trace.append(
                {
                    "node": "execute_tools",
                    "tool": tool_name,
                    "args": tool_args,
                    "status": "error",
                    "summary": friendly_err,
                }
            )

    return {
        "messages": tool_messages,
        "sources": discovered_sources,
        "iteration_count": iteration + 1,
        "errors": errors,
        "execution_trace": trace,
    }


def make_responder_node(llm: BaseChatModel) -> Callable[[ResearchState], dict[str, Any]]:
    """Create the `responder` synthesis node that produces cited research answers."""

    def responder_node(state: ResearchState) -> dict[str, Any]:
        messages = state.get("messages", [])
        current_query = state.get("current_query", "").strip()
        sources = state.get("sources", [])
        errors = list(state.get("errors", []))
        trace = list(state.get("execution_trace", []))

        if not current_query:
            polite_msg = AIMessage(
                content=(
                    "Please enter a research topic or question so I can investigate it for you "
                    "(for example: *'Compare LangGraph cyclic workflows against linear LLM chains'*)."
                )
            )
            trace.append(
                {"node": "responder", "status": "warning", "summary": "Prompted user for non-empty input."}
            )
            return {"messages": [polite_msg], "execution_trace": trace}

        sources_catalogue = _format_sources_for_prompt(sources)
        error_context = (
            "\nOperational Resilience Note (Errors Handled During Turn):\n"
            + "\n".join(f"- {e}" for e in errors)
            + "\nBriefly acknowledge if a primary tool experienced an outage and that you "
            "automatically recovered using alternative verified tools."
            if errors
            else ""
        )

        system_prompt = (
            "You are an Expert AI Research Assistant producing clear, well-structured, "
            "evidence-backed responses.\n\n"
            "Citation & Quality Requirements:\n"
            "1. Ground factual claims strictly in the Verified Source Catalogue below and the "
            "conversation history. Cite sources inline using bracketed numbers like `[1]`, `[2]`.\n"
            "2. Maintain full multi-turn continuity—if the user refers to 'previous findings', "
            "'the second point', or asks for a comparison table, honor the conversation context.\n"
            "3. Organize complex research responses with clear Markdown headings, bullet points, "
            "or comparison tables where helpful.\n"
            "4. Conclude every factual response with a `### Sources` section listing ONLY the "
            "sources you actually cited, formatted as:\n"
            "   - `[id]` **Title** (*Source Type*) — `URL or Document Path`\n"
            "5. Never fabricate URLs or citation numbers outside the Verified Source Catalogue.\n"
            f"{error_context}\n\n"
            f"=== VERIFIED SOURCE CATALOGUE ===\n{sources_catalogue}\n================================="
        )

        try:
            final_response = llm.invoke([SystemMessage(content=system_prompt), *messages])
            answer_text = extract_text_content(final_response.content).strip()
            ai_message = AIMessage(content=answer_text)
            trace.append(
                {
                    "node": "responder",
                    "status": "ok",
                    "summary": (
                        f"Synthesized grounded response ({len(answer_text)} chars) with "
                        f"{len(sources)} source(s) available in thread."
                    ),
                }
            )
        except Exception as exc:
            err_msg = f"Responder synthesis encountered an API error: {exc}"
            errors.append(err_msg)
            fallback_sources = "\n".join(
                f"- [{s.get('citation_id')}] **{s.get('title')}** — `{s.get('url')}`"
                for s in sources
            )
            fallback_content = (
                "### Service Recovery Notice\n"
                f"The language model encountered an unexpected error while formatting the final report (`{exc}`).\n\n"
                "However, the following verified sources were successfully retrieved and preserved in your session state:\n"
                f"{fallback_sources or '- No external sources retrieved yet.'}"
            )
            ai_message = AIMessage(content=fallback_content)
            trace.append({"node": "responder", "status": "error", "summary": err_msg})

        return {
            "messages": [ai_message],
            "errors": errors,
            "execution_trace": trace,
        }

    return responder_node


# ==============================================================================
# Conditional Edge Routers
# ==============================================================================

def route_after_planner(
    state: ResearchState,
) -> Literal["researcher", "responder"]:
    """
    Conditional Edge 1:
    Routes to `researcher` if new external evidence is required, or fast-paths
    directly to `responder` when follow-up queries can be answered from memory.
    """
    plan = state.get("research_plan", {})
    if not state.get("current_query", "").strip():
        return "responder"
    if plan.get("needs_external_research", True):
        return "researcher"
    return "responder"


def route_after_researcher(
    state: ResearchState,
) -> Literal["execute_tools", "responder"]:
    """
    Conditional Edge 2:
    Inspects the latest message in `state["messages"]`. If the `researcher` node
    emitted `tool_calls` AND `iteration_count < max_iterations`, routes to
    `execute_tools`; otherwise transitions to `responder` for final synthesis.
    """
    messages = state.get("messages", [])
    iteration = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 3)

    if iteration >= max_iterations or not messages:
        return "responder"

    last_msg = messages[-1]
    if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
        return "execute_tools"

    return "responder"
