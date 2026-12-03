"""
Shared state structure for the LangGraph workflow.
Keeps track of messages, research plans, cited sources, errors, and step logs.
"""

from __future__ import annotations

from typing import Annotated, Any
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class SourceRecord(TypedDict, total=False):
    """One saved reference (web page, local doc section, or paper)."""

    citation_id: int
    title: str
    url: str
    snippet: str
    source_type: str


class ResearchPlanSchema(BaseModel):
    """Output format for the planner node."""

    needs_external_research: bool = Field(
        description=(
            "True if we need to run search tools. False if we can answer "
            "directly from the chat history (like summarizing previous replies)."
        )
    )
    reasoning: str = Field(
        description="Short reason explaining the routing decision."
    )
    sub_queries: list[str] = Field(
        default_factory=list,
        description="1 to 3 short search queries for the topic.",
    )
    recommended_tools: list[str] = Field(
        default_factory=list,
        description="Which tools to try: retrieve_local_documents, web_search, arxiv_paper_search.",
    )


def merge_sources(
    existing: list[SourceRecord] | None,
    incoming: list[SourceRecord] | None,
) -> list[SourceRecord]:
    """
    Combines old and new sources without duplicates.
    Keeps the same citation numbers ([1], [2], ...) across multiple turns.
    """
    saved: list[SourceRecord] = list(existing or [])
    new_items: list[SourceRecord] = list(incoming or [])

    if any(item.get("__reset__") for item in new_items):  # type: ignore[typeddict-item]
        return []

    # Track URLs we already have so we don't add duplicates
    url_index: dict[str, int] = {
        str(src.get("url", "")).strip().lower(): i
        for i, src in enumerate(saved)
        if src.get("url")
    }

    for item in new_items:
        url = str(item.get("url", "")).strip()
        if not url:
            continue

        key = url.lower()
        if key in url_index:
            # Update snippet if the new one has more detail
            idx = url_index[key]
            if len(item.get("snippet", "")) > len(saved[idx].get("snippet", "")):
                saved[idx] = {**saved[idx], "snippet": item.get("snippet", "")}
        else:
            record: SourceRecord = {
                "citation_id": len(saved) + 1,
                "title": item.get("title", "Untitled Source"),
                "url": url,
                "snippet": item.get("snippet", ""),
                "source_type": item.get("source_type", "External Source"),
            }
            url_index[key] = len(saved)
            saved.append(record)

    return saved


class ResearchState(TypedDict, total=False):
    """Main state dictionary passed between all LangGraph nodes."""

    # Chat messages (LangGraph appends new messages automatically via add_messages)
    messages: Annotated[list[BaseMessage], add_messages]

    # Latest question from the user
    current_query: str

    # Plan created by the planner node
    research_plan: dict[str, Any]

    # Saved sources across turns (deduplicated via merge_sources)
    sources: Annotated[list[SourceRecord], merge_sources]

    # Loop counter so the agent stops after max_iterations
    iteration_count: int
    max_iterations: int

    # Any tool or API errors caught during this turn
    errors: list[str]

    # Log of which nodes ran, shown in the UI/CLI
    execution_trace: list[dict[str, Any]]
