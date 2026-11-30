# 🎥 Demo Recording & Live Walkthrough Guide (2–3 Minutes)

This guide gives you a concise, high-impact **2.5-minute walkthrough script** covering every evaluation criterion in **Section 1.3.3 (Demo)** of the SuDu AI Pre-Task:
1. Agent handling a **multi-step query** across **multiple tools**
2. **Conversation state & citations** maintained across turns (backed by SQLite)
3. **Graceful error handling** when a tool fails

---

## Pre-Recording Checklist (30 seconds before hitting Record)
1. Ensure `.env` in the project folder contains your valid `GOOGLE_API_KEY=...`
2. Launch the Streamlit Web UI from PowerShell:
   ```powershell
   python -m streamlit run app.py
   ```
3. Click **➕ New Thread** in the left sidebar so you start with a clean thread (e.g., `session-a1b2c3`), and open your screen recorder (OBS Studio, Loom, or Windows `Win + Alt + R` / Snipping Tool Video).

---

## Step-by-Step 2.5-Minute Recording Script

### Scene 1 — Architecture Overview (0:00 – 0:25)
- **Action:** Expand **"🗺️ View LangGraph Architecture & Demo Prompts"** at the top of the app.
- **What to say:**
  > *"Hi SuDu AI team, I'm Kimi. This is my LangGraph Research Assistant Agent. It uses a 4-node stateful workflow—Planner, Researcher, Resilient Tool Executor, and Responder—connected via conditional edges, backed by SQLite state persistence, and equipped with three tools: live web search, local knowledge base BM25 retrieval, and ArXiv paper search."*

### Scene 2 — Multi-Step Query & Multi-Tool Execution (0:25 – 1:15)
- **Action:** Click preset button **"1️⃣ Multi-Tool Research: LangGraph vs Linear Chains + ReAct Papers"** (or type it into the chat input).
- **Keep the `Executing LangGraph Research Workflow...` status box visible** while it runs, then expand **"📚 Verified Sources in Thread"**.
- **What to say:**
  > *"First, let's test a multi-step query combining architectural concepts and academic papers. Notice the live execution trace: the Planner decomposes the prompt into targeted sub-queries, the Researcher dispatches multiple tools (`retrieve_local_documents` and `arxiv_paper_search`), and the Responder synthesizes a structured answer with numbered inline citations `[1]`, `[2]` mapped directly to our Verified Sources catalogue."*

### Scene 3 — Multi-Turn State Persistence & Conditional Fast-Path (1:15 – 1:55)
- **Action:** Click preset button **"3️⃣ Multi-Turn Memory Test: Executive Summary Table of Previous Turn"** (or ask: *"Based on our conversation so far, summarize the key findings into an executive comparison table."*). Then hit **F5 (browser refresh)** after it replies to show the entire conversation & sources reload automatically from SQLite!
- **What to say:**
  > *"Next, let's test multi-turn state persistence. Because I'm asking a follow-up about findings already in memory, watch the conditional edge after the Planner: it fast-paths directly from `planner` to `responder` without wasting redundant external API calls, while preserving our exact citation IDs. And because we use LangGraph's `SqliteSaver`, even if I refresh the browser or switch threads in the sidebar, the full conversation state and source registry persist on disk."*

### Scene 4 — Graceful Error Handling & Automatic Tool Fallback (1:55 – 2:35)
- **Action:**
  1. In the left sidebar under **🛡️ Resilience & Error Demo**, toggle ON **"Simulate Web Search Outage (504)"**.
  2. Ask: *"Search the web and internal briefings for enterprise AI adoption trends and NAIO governance in Malaysia."*
- **Point out** the yellow **🛡️ Graceful Error Recovery** banner and the completed report below it.
- **What to say:**
  > *"Finally, let's demonstrate graceful error handling. I've enabled fault injection to simulate an HTTP 504 timeout on `web_search`. Instead of crashing the graph, our Resilient Tool Executor catches the exception, logs a structured diagnostic in state, and returns a recovery instruction to the Researcher—which automatically pivots to our local knowledge base retriever to still deliver a fully cited briefing on Malaysia's NAIO and PDPA landscape. Thank you for watching!"*
