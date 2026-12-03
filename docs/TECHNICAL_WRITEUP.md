# Technical Write-Up: LangGraph Research Assistant Agent

## 1. Architecture Overview

This project is a stateful research assistant built with **Python** and **LangGraph**. Instead of putting everything into one big prompt, I split the workflow into **4 separate nodes** connected by **2 conditional edges**, with **SQLite** saving the conversation state after every step.

```mermaid
flowchart LR
    START((START)) --> P["1. Planner<br/>(Plan & Route)"]
    P -- "Needs search" --> R["2. Researcher<br/>(Pick Tools)"]
    P -- "Follow-up from memory" --> S["4. Responder<br/>(Cited Answer)"]
    R -- "Tool call & under limit" --> T["3. Tool Executor<br/>(Run + Catch Errors)"]
    T -- "Results + Sources" --> R
    R -- "Done or max rounds" --> S
    S --> END((END))
```

### What Each Part Does
- **Shared State (`src/state.py`):** Holds `messages` (chat history), `research_plan`, `sources` (deduplicated links/files with fixed `[1]`, `[2]` numbers), `iteration_count`, `errors`, and `execution_trace`.
- **1. `planner` (`src/nodes.py`):** Checks the latest user question against previous chat turns. If it's a new topic, it creates 1–3 search sub-queries. If it's a follow-up (like *"turn your last answer into a table"*), it routes directly to `responder` to save time and API calls.
- **2. `researcher` (`src/nodes.py`):** Uses tool calling (`bind_tools`) to pick from 3 tools: `retrieve_local_documents` (BM25 search over `knowledge_base/`), `web_search` (DuckDuckGo with Wikipedia backup), and `arxiv_paper_search` (ArXiv with OpenAlex backup).
- **3. `execute_tools` (`src/nodes.py`):** Runs the requested tools inside `try/except`, extracts returned URLs/file paths into `state["sources"]`, and turns any tool crash into a helpful error message so the researcher can switch to another tool instead of crashing.
- **4. `responder` (`src/nodes.py`):** Writes the final Markdown answer using the collected sources and adds inline `[1]`, `[2]` citations plus a `### Sources` list.
- **Persistence (`src/graph.py`):** Uses LangGraph's `SqliteSaver` (`data/checkpoints.sqlite`) keyed by `thread_id`, so chat history and sources stay saved even after refreshing the browser or restarting the app.

---

## 2. Design Decisions and Trade-Offs

1. **Adding a `planner` Node Before the Tool Loop**
   - *Why:* In a basic ReAct loop, the AI sometimes forgets parts of a long question or runs unnecessary web searches on simple follow-up questions.
   - *Trade-off:* It adds one extra LLM call on new topics, but follow-up questions become much faster because `route_after_planner` skips the search loop completely.

2. **Custom `execute_tools` Node + Dedicated `sources` List**
   - *Why:* Instead of relying only on LangGraph's default `ToolNode`, writing my own `execute_tools_node` and `merge_sources` reducer lets me pull out clean URLs, remove duplicates across turns, and keep citation numbers (`[1]`, `[2]`, ...) consistent.
   - *Trade-off:* Slightly more code to maintain, but much better control over citations and error handling.

3. **Pure-Python BM25 for Local Documents vs. Vector Database**
   - *Why:* I split Markdown files by `##` headings and scored them with Okapi BM25 in plain Python.
   - *Trade-off:* Pure keyword search doesn't understand synonyms as well as dense embeddings, though the LLM's query planning helps cover that gap. In return, the project installs quickly on any laptop or Streamlit Cloud without heavy PyTorch or FAISS dependencies.

4. **SQLite Checkpointer (`SqliteSaver`) vs. In-Memory (`MemorySaver`)**
   - *Why:* `MemorySaver` wipes everything when the script stops. `SqliteSaver` saves threads to disk so users can refresh the page or switch between saved chats.
   - *Trade-off:* Required configuring `check_same_thread=False` and `isolation_level=None` so Streamlit reruns can safely read and write to SQLite right away.

---

## 3. What I Would Improve With More Time

1. **Hybrid Search (Embeddings + BM25) & PDF Support:** Combine semantic embeddings with BM25 so local retrieval handles synonyms better, and allow uploading PDF/DOCX files with page-number citations.
2. **Parallel Tool/Sub-Query Execution:** Run multiple sub-queries in parallel using LangGraph's `Send` API to cut waiting time on broad topics.
3. **Citation Checker Node:** Add a quick verification step before `responder` finishes to double-check that every `[n]` citation actually matches the retrieved snippet.
4. **Streaming Tokens & Eval Set:** Stream the final answer word-by-word in the UI and build a small evaluation script to measure citation accuracy automatically.

---

## 4. One Challenge I Faced and How I Solved It

### Challenge: Broken Multi-Turn Chat History After Loop Limits & Tool Errors
While testing multi-turn threads with Gemini and `SqliteSaver`, I hit a subtle bug: Gemini strictly checks the order of messages (`HumanMessage -> AIMessage(tool_calls) -> ToolMessage -> AIMessage`). Two situations broke Turn 2 in saved threads:
1. If `researcher` hit `max_iterations` while still trying to make a tool call, routing straight to `responder` left an unanswered `tool_call` in SQLite—causing the next turn to fail.
2. If `researcher` added a plain text message (*"Done researching"*) right before `responder` added the final answer, two `AIMessage`s ended up back-to-back in chat history.

### Solution
I fixed both at the node level in `src/nodes.py`:
- `researcher_node` checks `if iteration >= max_iterations` **before** calling the tool-bound model, so it never saves an unexecuted `tool_call`.
- When `researcher_node` has enough info (`tool_calls == []`), it updates `execution_trace` without adding an extra `AIMessage`, leaving `responder_node` to write the single final reply for that turn.
- Whenever a tool fails (like a simulated HTTP 504 timeout), `execute_tools_node` still returns a valid `ToolMessage` with the matching `tool_call_id` and a hint to use a backup tool, keeping the message history valid across turns.
