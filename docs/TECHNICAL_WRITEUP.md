# Technical Write-Up: LangGraph Research Assistant Agent

**Candidate:** Kimi (`github.com/kimister12`)  
**Assessment:** SuDu AI Internship Pre-Task — Building a Research Assistant Agent using LangGraph  

---

## 1. System Architecture

The Research Assistant is implemented as a cyclic, stateful graph (`StateGraph[ResearchState]`) using **LangGraph** and **Google Gemini (`gemini-3.8-flash`)**. Rather than relying on a single monolithic prompt loop, the system separates **strategic planning**, **iterative evidence gathering**, **fault-tolerant tool execution**, and **citation-grounded synthesis** across four distinct nodes and two conditional edges.

```mermaid
flowchart LR
    START((START)) --> P["1. Planner Node<br/>(Query Analysis & Plan)"]
    P -- "route_after_planner:<br/>needs_external_research = True" --> R["2. Researcher Node<br/>(Tool Selection Loop)"]
    P -- "route_after_planner:<br/>Follow-up / Empty Input" --> S["4. Responder Node<br/>(Cited Report Synthesis)"]
    R -- "route_after_researcher:<br/>tool_calls & iter < max" --> T["3. Execute Tools Node<br/>(Resilient Runner + Source Parser)"]
    T -- "ToolMessages + Sources" --> R
    R -- "route_after_researcher:<br/>Complete or Max Iter" --> S
    S --> END((END))
```

### Node & State Responsibilities
- **Shared `ResearchState` (`src/state.py`):** Tracks `messages` (via LangGraph's `add_messages` reducer), `research_plan`, `sources` (via a custom deduplicating `merge_sources` reducer that preserves stable `[1]..[N]` citation IDs across turns), `iteration_count`, `errors`, and `execution_trace`.
- **1. `planner` (`src/nodes.py`):** Inspects the user's prompt alongside conversation history and already-collected thread sources using `llm.with_structured_output(ResearchPlanSchema)` to decompose complex topics into targeted sub-queries—or bypasses search entirely when a follow-up question can be answered from memory.
- **2. `researcher` (`src/nodes.py`):** Invokes `llm.bind_tools(...)` across three complementary tools: `retrieve_local_documents` (section-aware Okapi BM25 lexical search over `knowledge_base/`), `web_search` (live DuckDuckGo search with automatic Wikipedia REST fallback), and `arxiv_paper_search` (live academic preprints via the ArXiv XML API).
- **3. `execute_tools` (`src/nodes.py`):** Custom resilient tool runner that wraps each tool call in structured exception handling, extracts verified URLs/URIs into `state["sources"]`, increments `iteration_count`, and converts failures into actionable diagnostic `ToolMessage`s instead of crashing the workflow.
- **4. `responder` (`src/nodes.py`):** Synthesizes findings exclusively from conversation context and the numbered Verified Source Catalogue, enforcing inline `[n]` citations and a structured `### Sources` block.
- **Persistence Layer (`src/graph.py`):** Uses `SqliteSaver` (`data/checkpoints.sqlite`) keyed by `thread_id` so conversations, plans, and accumulated sources persist across both turns and full application restarts.

---

## 2. Key Design Decisions and Trade-Offs

1. **Hybrid Plan-First + Bounded ReAct Loop vs. Pure ReAct**
   - *Decision:* Placed a dedicated `planner` node with a conditional fast-path edge ahead of the cyclic `researcher <-> execute_tools` loop, capped by `max_iterations = 3`.
   - *Trade-Off:* Adds one lightweight structured LLM call on initial research turns (~0.7s latency with Gemini Flash), but eliminates two major failure modes of pure ReAct: (a) **goal drift** on multi-part prompts, and (b) **wasted tool calls/latency** on conversational follow-ups like *"Summarize your previous answer as a table"*, which route directly `planner -> responder`.

2. **Custom `execute_tools` Node + Dedicated `sources` Channel vs. Prebuilt `ToolNode`**
   - *Decision:* Implemented a custom `execute_tools_node` and `merge_sources` reducer rather than relying solely on `langgraph.prebuilt.ToolNode` and raw `ToolMessage` text.
   - *Trade-Off:* Slightly more custom code (~90 lines), but provides deterministic URL extraction, automatic source deduplication across multi-turn sessions, and granular error recovery telemetry (`state["errors"]`) that can be surfaced directly in the Streamlit UI and CLI.

3. **Zero-Dependency Okapi BM25 Local Retriever vs. Heavy Local Embedding Models**
   - *Decision:* Built heading-aware (`##`) Markdown chunking paired with pure-Python Okapi BM25 + heading boost for `retrieve_local_documents`.
   - *Trade-Off:* Pure lexical BM25 lacks dense paraphrase matching (e.g., matching synonyms with zero shared tokens), which is mitigated because the `planner` and `researcher` LLMs naturally expand domain keywords. In exchange, repository setup stays fast, deterministic, and free of multi-gigabyte PyTorch/FAISS wheel issues during evaluation.

4. **`SqliteSaver` Disk Checkpointing vs. `MemorySaver`**
   - *Decision:* Used `SqliteSaver` as the default checkpointer (`MemorySaver` retained for fast unit tests).
   - *Trade-Off:* Requires managing a thread-safe SQLite connection (`check_same_thread=False` for Streamlit reruns), but delivers genuine durable persistence across terminal invocations and browser reloads.

---

## 3. What I Would Improve With More Time

1. **Hybrid Semantic + Lexical Retrieval with Cross-Encoder Reranking:** Combine dense embeddings (`gemini-embedding-001` + `sqlite-vec` or `Chroma`) with BM25 via Reciprocal Rank Fusion (RRF), plus PDF/DOCX ingestion with page-number metadata.
2. **Parallel Sub-Query Fan-Out via LangGraph `Send` API:** Currently, multi-query research executes sequentially across 1–3 iterations; fanning independent `sub_queries` out to parallel worker subgraphs via LangGraph's map-reduce `Send` primitive would cut multi-hop latency by ~40%.
3. **Dedicated Citation Verifier / Hallucination Critic Node:** Insert an automated `verifier` node after `responder` that cross-checks every `[n]` claim against the retrieved snippet and loops back for revision if unsupported claims are detected.
4. **Token-Level Streaming & LangSmith Evaluation Harness:** Stream final synthesis tokens incrementally via `astream_events` and benchmark faithfulness and citation precision across a 50-question golden dataset.

---

## 4. One Challenge Faced and How I Solved It

### Challenge: Multi-Turn Message-Sequence Corruption During Tool Failures & Iteration Caps
While integrating cyclic tool calling with `ChatGoogleGenerativeAI` and `SqliteSaver`, I encountered a subtle state-persistence bug: Gemini strictly validates message turn ordering (`HumanMessage -> AIMessage(tool_calls) -> ToolMessage -> AIMessage`). Two edge cases broke subsequent turns in persisted threads:
1. When `iteration_count` hit `max_iterations` while `researcher` still emitted `tool_calls`, routing directly to `responder` left an `AIMessage(tool_calls=[...])` in state **without** matching `ToolMessage` responses—causing Gemini to reject Turn 2 with an invalid message-sequence error.
2. Conversely, when `researcher` finished gathering evidence and emitted a plain `AIMessage("Research complete")` followed immediately by `responder` emitting the final report `AIMessage`, two consecutive `AIMessage`s were persisted back-to-back.

### Solution
I enforced strict message-history invariants across node boundaries in `src/nodes.py`:
- **Pre-Call Iteration Guardrail:** `researcher_node` checks `if iteration >= max_iterations` *before* invoking the tool-bound model, transitioning cleanly to `responder` without appending unexecuted `tool_calls`.
- **Clean Evidence Handoff:** When `researcher_node` confirms evidence sufficiency (`tool_calls == []`), it records completion in `execution_trace` without appending a redundant intermediate `AIMessage`, allowing `responder_node` to emit the single authoritative `AIMessage` for that turn.
- **Structured Error `ToolMessage`s:** Whenever a tool fails (such as a simulated HTTP 504 timeout in `web_search`), `execute_tools_node` always returns a valid `ToolMessage` paired to the exact `tool_call_id` with recovery instructions, preserving valid message topology while allowing the agent to pivot seamlessly to `retrieve_local_documents` or `arxiv_paper_search`.
