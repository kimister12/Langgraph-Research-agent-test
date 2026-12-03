"""
LangGraph node functions and conditional routing logic.

Nodes:
1. planner       - checks if the question needs search tools or can use chat memory
2. researcher    - picks which tools to call based on the plan
3. execute_tools - runs the tools, saves sources, and catches errors safely
4. responder     - writes the final answer with [1], [2] citations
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
    """Turn model output into plain text (handles both string and block-list formats)."""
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


def _summarize_history(messages: list[BaseMessage], max_turns: int = 6) -> str:
    """Build a short text summary of recent user/assistant turns for the planner."""
    lines: list[str] = []
    for msg in messages[:-1]:
        if isinstance(msg, HumanMessage):
            text = extract_text_content(msg.content).strip()
            if text:
                lines.append(f"User: {text[:350]}")
        elif isinstance(msg, AIMessage) and not msg.tool_calls:
            text = extract_text_content(msg.content).strip()
            if text:
                lines.append(f"Assistant: {text[:450]}...")
    if not lines:
        return "No previous messages in this chat yet."
    return "\n".join(lines[-max_turns:])


def _format_sources(sources: list[SourceRecord]) -> str:
    """Format saved sources into a numbered list for the responder prompt."""
    if not sources:
        return "No sources collected yet."

    blocks: list[str] = []
    for src in sources:
        blocks.append(
            f"[{src.get('citation_id', '?')}] {src.get('title', 'Untitled')}\n"
            f"    Type: {src.get('source_type', 'Source')} | Link: {src.get('url', '')}\n"
            f"    Excerpt: {src.get('snippet', '')}"
        )
    return "\n\n".join(blocks)


# --- Node 1: Planner ---

def make_planner_node(llm: BaseChatModel) -> Callable[[ResearchState], dict[str, Any]]:
    """Creates the planner node using the active LLM."""

    def planner_node(state: ResearchState) -> dict[str, Any]:
        messages = state.get("messages", [])
        saved_sources = state.get("sources", [])
        max_iter = state.get("max_iterations", 3)

        # Grab the latest user message
        query = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                query = extract_text_content(msg.content).strip()
                break

        # Handle blank input safely without calling any tools
        if not query:
            return {
                "current_query": "",
                "iteration_count": 0,
                "max_iterations": max_iter,
                "errors": ["Empty query received."],
                "research_plan": {
                    "needs_external_research": False,
                    "reasoning": "User sent an empty message.",
                    "sub_queries": [],
                    "recommended_tools": [],
                },
                "execution_trace": [
                    {"node": "planner", "status": "warning", "summary": "Empty query; skipping search."}
                ],
            }

        history_text = _summarize_history(messages)
        source_titles = (
            ", ".join(f"[{s.get('citation_id')}] {s.get('title')}" for s in saved_sources)
            if saved_sources
            else "None"
        )

        system_prompt = (
            "You are the Strategic Research Planner for an AI research assistant.\n"
            "Look at the user's latest question, past chat messages, and saved sources.\n\n"
            "Available tools:\n"
            "1. `retrieve_local_documents`: searches local notes in knowledge_base/ "
            "(LangGraph, RAG, Malaysia AI / NAIO / PDPA, LLM cost).\n"
            "2. `web_search`: searches the web for news and general info.\n"
            "3. `arxiv_paper_search`: searches ArXiv/OpenAlex for academic papers.\n\n"
            "Rules:\n"
            "- Set `needs_external_research = true` if the user asks about a new topic or wants new facts/papers.\n"
            "- Set `needs_external_research = false` ONLY for follow-ups about things we already answered "
            "(like 'turn that into a table' or 'summarize the previous answer') when sources already exist.\n"
            "- If searching, create 1 to 3 short `sub_queries` and pick useful tools.\n\n"
            "Reply with ONLY a JSON object using these keys:\n"
            "{\n"
            '  "needs_external_research": true,\n'
            '  "reasoning": "Short explanation",\n'
            '  "sub_queries": ["query 1", "query 2"],\n'
            '  "recommended_tools": ["retrieve_local_documents", "web_search"]\n'
            "}"
        )

        user_prompt = (
            f"Previous Conversation:\n{history_text}\n\n"
            f"Saved Sources in Thread:\n{source_titles}\n\n"
            f"Latest User Request:\n{query}"
        )

        errors: list[str] = []
        try:
            reply = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
            text = extract_text_content(reply.content).strip()
            # Pull out the JSON object even if the model wraps it in ```json ... ```
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise ValueError("Planner output did not include valid JSON.")
            plan_data = ResearchPlanSchema.model_validate(json.loads(text[start : end + 1])).model_dump()
        except Exception as exc:
            # Fall back to normal search if JSON parsing fails
            errors.append(f"Planner fallback used: {exc}")
            plan_data = {
                "needs_external_research": True,
                "reasoning": "Defaulted to searching local docs and web.",
                "sub_queries": [query],
                "recommended_tools": ["retrieve_local_documents", "web_search"],
            }

        action_label = "Searching external tools" if plan_data.get("needs_external_research", True) else "Answering from chat memory"
        trace_step = {
            "node": "planner",
            "status": "ok" if not errors else "warning",
            "summary": f"{action_label} — {plan_data.get('reasoning', '')}",
            "sub_queries": plan_data.get("sub_queries", []),
            "recommended_tools": plan_data.get("recommended_tools", []),
        }

        return {
            "current_query": query,
            "research_plan": plan_data,
            "iteration_count": 0,
            "max_iterations": max_iter,
            "errors": errors,
            "execution_trace": [trace_step],
        }

    return planner_node


# --- Node 2: Researcher ---

def make_researcher_node(llm: BaseChatModel) -> Callable[[ResearchState], dict[str, Any]]:
    """Creates the researcher node with all research tools attached."""
    tool_llm = llm.bind_tools(RESEARCH_TOOLS)

    def researcher_node(state: ResearchState) -> dict[str, Any]:
        messages = state.get("messages", [])
        plan = state.get("research_plan", {})
        iteration = state.get("iteration_count", 0)
        max_iter = state.get("max_iterations", 3)
        sources = state.get("sources", [])
        errors = list(state.get("errors", []))
        trace = list(state.get("execution_trace", []))

        # Stop calling tools if we already hit the loop limit
        if iteration >= max_iter:
            trace.append(
                {
                    "node": "researcher",
                    "status": "ok",
                    "summary": f"Reached max tool rounds ({iteration}/{max_iter}); moving to responder.",
                }
            )
            return {"execution_trace": trace}

        err_note = (
            "\nNote — Errors seen earlier in this turn:\n"
            + "\n".join(f"- {e}" for e in errors)
            + "\nDo not retry a broken tool; use another working tool instead."
            if errors
            else ""
        )

        system_prompt = (
            "You are the researcher step in a LangGraph agent.\n"
            f"Search round: {iteration + 1} of {max_iter}.\n"
            f"Planned queries: {json.dumps(plan.get('sub_queries', []))}\n"
            f"Suggested tools: {json.dumps(plan.get('recommended_tools', []))}\n"
            f"Sources collected so far: {len(sources)}\n"
            f"{err_note}\n\n"
            "Instructions:\n"
            "1. Call one or more tools (`retrieve_local_documents`, `web_search`, `arxiv_paper_search`) "
            "if you still need info. Try combining at least 2 tools on broad topics.\n"
            "2. Once you have enough info to answer well, do NOT call any more tools — just reply "
            "'RESEARCH_COMPLETE' so the responder node can write the final answer."
        )

        try:
            reply: AIMessage = tool_llm.invoke([SystemMessage(content=system_prompt), *messages])
        except Exception as exc:
            msg = f"Researcher model call failed ({exc}); moving to responder."
            errors.append(msg)
            trace.append({"node": "researcher", "status": "error", "summary": msg})
            return {"errors": errors, "execution_trace": trace}

        calls = getattr(reply, "tool_calls", None) or []
        if calls:
            names = [tc.get("name", "unknown") for tc in calls]
            trace.append(
                {
                    "node": "researcher",
                    "status": "ok",
                    "summary": f"Round {iteration + 1}: Calling {', '.join(names)}",
                    "tool_calls": [{"name": tc.get("name"), "args": tc.get("args")} for tc in calls],
                }
            )
            return {"messages": [reply], "execution_trace": trace}

        # Done searching — skip adding an extra chat message so responder writes the only reply
        trace.append(
            {
                "node": "researcher",
                "status": "ok",
                "summary": "Enough info gathered; handing off to responder.",
            }
        )
        return {"execution_trace": trace}

    return researcher_node


# --- Node 3: Tool Executor ---

def execute_tools_node(state: ResearchState) -> dict[str, Any]:
    """
    Runs each tool requested by the researcher.
    Saves returned links/docs into `sources` and catches any errors safely.
    """
    messages = state.get("messages", [])
    iteration = state.get("iteration_count", 0)
    errors = list(state.get("errors", []))
    trace = list(state.get("execution_trace", []))

    last_msg = messages[-1] if messages else None
    calls = getattr(last_msg, "tool_calls", []) if isinstance(last_msg, AIMessage) else []

    tool_replies: list[ToolMessage] = []
    new_sources: list[SourceRecord] = []

    for tc in calls:
        name = tc.get("name", "")
        args = tc.get("args", {})
        call_id = tc.get("id", f"call_{iteration}_{name}")

        tool_fn = TOOLS_BY_NAME.get(name)
        if tool_fn is None:
            err = f"Unknown tool `{name}`."
            errors.append(err)
            tool_replies.append(
                ToolMessage(
                    content=json.dumps({"tool": name, "status": "error", "error": err}),
                    name=name,
                    tool_call_id=call_id,
                )
            )
            trace.append({"node": "execute_tools", "tool": name, "status": "error", "summary": err})
            continue

        try:
            raw_out: str = tool_fn.invoke(args)

            # Pull structured results into state["sources"] for citations
            found = 0
            try:
                data = json.loads(raw_out)
                for item in data.get("results", []):
                    if item.get("url"):
                        new_sources.append(
                            {
                                "title": item.get("title", "Untitled Source"),
                                "url": item.get("url", ""),
                                "snippet": item.get("snippet", ""),
                                "source_type": item.get("source_type", name),
                            }
                        )
                        found += 1
            except json.JSONDecodeError:
                pass

            tool_replies.append(ToolMessage(content=raw_out, name=name, tool_call_id=call_id))
            trace.append(
                {
                    "node": "execute_tools",
                    "tool": name,
                    "args": args,
                    "status": "ok",
                    "summary": f"`{name}` returned {found} source(s).",
                }
            )
        except Exception as exc:
            # Catch tool failures cleanly and tell the researcher to try another tool
            err_msg = f"Tool `{name}` failed: {exc}"
            errors.append(err_msg)
            fallback_msg = json.dumps(
                {
                    "tool": name,
                    "status": "error",
                    "error": str(exc),
                    "hint": "Try retrieve_local_documents or arxiv_paper_search instead.",
                },
                indent=2,
            )
            tool_replies.append(ToolMessage(content=fallback_msg, name=name, tool_call_id=call_id))
            trace.append(
                {
                    "node": "execute_tools",
                    "tool": name,
                    "args": args,
                    "status": "error",
                    "summary": err_msg,
                }
            )

    return {
        "messages": tool_replies,
        "sources": new_sources,
        "iteration_count": iteration + 1,
        "errors": errors,
        "execution_trace": trace,
    }


# --- Node 4: Responder ---

def make_responder_node(llm: BaseChatModel) -> Callable[[ResearchState], dict[str, Any]]:
    """Creates the final responder node that formats the cited answer."""

    def responder_node(state: ResearchState) -> dict[str, Any]:
        messages = state.get("messages", [])
        query = state.get("current_query", "").strip()
        sources = state.get("sources", [])
        errors = list(state.get("errors", []))
        trace = list(state.get("execution_trace", []))

        if not query:
            reply = AIMessage(
                content=(
                    "Please enter a research topic or question so I can look it up for you "
                    "(for example: *'Compare LangGraph workflows against linear LLM chains'*)."
                )
            )
            trace.append({"node": "responder", "status": "warning", "summary": "Asked user for input."})
            return {"messages": [reply], "execution_trace": trace}

        source_list_text = _format_sources(sources)
        err_note = (
            "\nErrors handled during this turn:\n"
            + "\n".join(f"- {e}" for e in errors)
            + "\nBriefly mention if a search tool was unavailable and that backup sources were used."
            if errors
            else ""
        )

        system_prompt = (
            "You are a helpful AI research assistant. Write a clear, well-organized answer.\n\n"
            "Rules:\n"
            "1. Base your facts on the saved sources below and the conversation history. "
            "Add inline citation numbers like `[1]`, `[2]`.\n"
            "2. Keep context from earlier turns (e.g. if the user asks for a summary table of previous points).\n"
            "3. Use clear Markdown headings, bullet points, or tables when helpful.\n"
            "4. End with a `### Sources` section listing only the sources you cited:\n"
            "   - `[id]` **Title** (*Source Type*) — `URL or file path`\n"
            "5. Never make up URLs or citation numbers that are not in the list below.\n"
            f"{err_note}\n\n"
            f"=== VERIFIED SOURCE CATALOGUE ===\n{source_list_text}\n================================="
        )

        try:
            resp = llm.invoke([SystemMessage(content=system_prompt), *messages])
            answer = extract_text_content(resp.content).strip()
            ai_msg = AIMessage(content=answer)
            trace.append(
                {
                    "node": "responder",
                    "status": "ok",
                    "summary": f"Wrote final answer ({len(answer)} chars) using {len(sources)} source(s).",
                }
            )
        except Exception as exc:
            err_text = f"Responder failed: {exc}"
            errors.append(err_text)
            saved_lines = "\n".join(
                f"- [{s.get('citation_id')}] **{s.get('title')}** — `{s.get('url')}`"
                for s in sources
            )
            ai_msg = AIMessage(
                content=(
                    "### Notice\n"
                    f"The AI model hit an error while writing the final summary (`{exc}`).\n\n"
                    "Here are the sources collected in your session:\n"
                    f"{saved_lines or '- No sources collected yet.'}"
                )
            )
            trace.append({"node": "responder", "status": "error", "summary": err_text})

        return {
            "messages": [ai_msg],
            "errors": errors,
            "execution_trace": trace,
        }

    return responder_node


# --- Conditional Edges ---

def route_after_planner(state: ResearchState) -> Literal["researcher", "responder"]:
    """Go to researcher if we need new info, or skip straight to responder for follow-ups."""
    if not state.get("current_query", "").strip():
        return "responder"
    plan = state.get("research_plan", {})
    return "researcher" if plan.get("needs_external_research", True) else "responder"


def route_after_researcher(state: ResearchState) -> Literal["execute_tools", "responder"]:
    """Loop to execute_tools if the model requested tools and hasn't hit max_iterations."""
    messages = state.get("messages", [])
    iteration = state.get("iteration_count", 0)
    max_iter = state.get("max_iterations", 3)

    if iteration >= max_iter or not messages:
        return "responder"

    last_msg = messages[-1]
    if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
        return "execute_tools"

    return "responder"
