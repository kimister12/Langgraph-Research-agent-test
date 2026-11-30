# Agentic AI Architectures and LangGraph Design Patterns

**Document ID:** KB-2026-001  
**Category:** AI Systems Architecture  
**Author:** Internal AI Engineering Research Group  
**Last Updated:** 2026-10-15  

## 1. Executive Summary
Modern enterprise AI applications are shifting from single-turn prompt-response pipelines and linear Directed Acyclic Graphs (DAGs) toward **stateful, cyclic agentic workflows**. Frameworks such as **LangGraph** model agent execution as a state machine (`StateGraph`), enabling explicit control over planning, iterative tool invocation, error recovery, human-in-the-loop checkpoints, and multi-turn memory persistence.

## 2. Linear Chains vs. Cyclic State Graphs
Traditional LLM chains execute a fixed sequence of steps (`Prompt -> LLM -> Parser`). While effective for deterministic text transformation, linear chains fail when:
- A search query returns zero or noisy results and must be reformulated dynamically.
- Complex multi-hop questions require combining findings from heterogeneous sources (e.g., internal enterprise documents plus live academic or web data).
- A primary external API times out, requiring the system to fall back to an alternative tool without losing conversation context.

LangGraph solves these limitations through three core primitives:
1. **Shared Typed State (`TypedDict` / Pydantic):** A centralized schema passed between nodes, updated deterministically via reducer functions (such as `add_messages` for chat history and custom deduplicating reducers for citations).
2. **Specialized Nodes:** Modular Python functions representing discrete cognitive or operational steps (e.g., `planner`, `researcher`, `execute_tools`, `responder`).
3. **Conditional Edges:** Dynamic routing functions that inspect current state (e.g., presence of `tool_calls`, iteration budgets, or plan complexity) to determine the next node at runtime.

## 3. Plan-and-Execute vs. Pure ReAct Loops
Pure ReAct (Reason + Act) agents interleave reasoning and tool execution step-by-step in a single prompt loop. However, benchmark evaluations across multi-hop research tasks show two common failure modes in pure ReAct:
- **Goal Drift:** After 3–4 tool calls, the model loses track of secondary sub-questions in the user's prompt.
- **Unbounded Loops:** Without explicit iteration tracking in graph state, an agent may repeatedly issue near-identical queries when information is scarce.

A **Hybrid Plan-First Research Graph** (`Planner -> Researcher <-> Tool Executor -> Responder`) mitigates both issues:
- The **Planner Node** first inspects conversation history and decomposes the user's request into targeted sub-questions—or bypasses external search altogether if the user asks a follow-up synthesis question (e.g., *"Convert those findings into an executive table"*).
- The **Researcher Node** executes against the structured plan within a strict `max_iterations` budget (typically 2–4 cycles).
- The **Responder Node** focuses exclusively on grounded synthesis and inline source attribution (`[1]`, `[2]`), separating evidence gathering from report formatting.

## 4. State Persistence and Multi-Turn Checkpointing
Production research assistants must maintain context across turns and application restarts. LangGraph's checkpointing layer (`MemorySaver` for ephemeral testing, `SqliteSaver` or `PostgresSaver` for durable persistence) snapshots the full graph state after every super-step under a `thread_id`. When a user sends a follow-up prompt in the same thread, the graph automatically hydrates prior `messages`, `sources`, and `research_notes`, enabling seamless multi-turn continuity.
