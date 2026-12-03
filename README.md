# 🔬 LangGraph Research Assistant Agent

An **AI Research Assistant Agent** built with **Python**, **LangGraph**, and **Google Gemini**.

The agent decomposes complex research topics, dynamically orchestrates three complementary tools (**Live Web Search**, **Local Knowledge Base Document Retrieval**, and **ArXiv Academic Search**), persists multi-turn conversation state in **SQLite**, cites verified sources inline (`[1]`, `[2]`), and recovers gracefully from tool/network failures.

---

## 🏗️ LangGraph Architecture

```mermaid
flowchart TD
    START(["START (User Query + thread_id)"]) --> PLANNER["1. Planner Node<br/>(Structured ResearchPlanSchema)"]

    PLANNER -- "needs_external_research = True" --> RESEARCHER["2. Researcher Node<br/>(LLM + Bound Tools)"]
    PLANNER -- "Follow-up answerable from memory<br/>or empty input" --> RESPONDER["4. Responder Node<br/>(Grounded Synthesis + Citations)"]

    RESEARCHER -- "Has tool_calls AND<br/>iteration_count < max_iterations" --> TOOLS["3. Resilient Tool Executor<br/>(Try/Except + Source Extraction)"]
    TOOLS -- "ToolMessages + Deduplicated Sources<br/>(or Recovery Hint on Error)" --> RESEARCHER

    RESEARCHER -- "Sufficient evidence gathered<br/>OR max_iterations reached" --> RESPONDER
    RESPONDER --> END(["END (Persisted to SQLite)"])
```

---

## 📂 Project Structure

```text
├── app.py                        # Interactive Streamlit Web UI (live node trace, thread switcher, fault injection)
├── cli.py                        # Rich interactive terminal CLI + single-shot runner
├── requirements.txt              # Python package dependencies
├── .env.example                  # Environment variable template
├── src/
│   ├── __init__.py
│   ├── config.py                 # Centralized `.env` & runtime settings loader
│   ├── state.py                  # `ResearchState` TypedDict, Pydantic schemas & `merge_sources` reducer
│   ├── tools.py                  # `web_search`, `retrieve_local_documents` (BM25), `arxiv_paper_search`
│   ├── nodes.py                  # `planner`, `researcher`, `execute_tools`, `responder` & conditional routers
│   └── graph.py                  # `StateGraph` compilation & thread-safe `SqliteSaver` checkpointer
├── knowledge_base/               # Local markdown technical briefs indexed by `retrieve_local_documents`
│   ├── 01_agentic_ai_and_langgraph_patterns.md
│   ├── 02_enterprise_rag_and_hallucination_mitigation.md
│   ├── 03_malaysia_and_asean_ai_ecosystem.md
│   └── 04_small_language_models_and_cost_optimization.md
├── docs/
│   ├── TECHNICAL_WRITEUP.md      # 1–2 page architecture & design trade-off write-up
│   └── DEMO_GUIDE.md             # Step-by-step walkthrough for live/video demonstration
└── tests/
    └── test_agent.py             # Automated pytest suite verifying routing, SQLite persistence & error recovery
```

---

## 🚀 Quick Start & Setup Instructions

### 1. Clone the Repository & Create Virtual Environment
```bash
git clone https://github.com/kimister12/Langgraph-Research-agent-test.git
cd Langgraph-Research-agent-test

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure a Free-Tier API Key
Copy `.env.example` to `.env` and add a free key from **any** of the 3 built-in 100% Free-Tier providers (no credit card required):
- **Google Gemini Free Tier:** [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) (`gemini-3.5-flash-lite`, `gemini-3.8-flash`)
- **Groq Cloud Free Tier:** [console.groq.com/keys](https://console.groq.com/keys) (`llama-3.3-70b-versatile`, `openai/gpt-oss-120b`)
- **OpenRouter `:free` Tier:** [openrouter.ai/keys](https://openrouter.ai/keys) (`meta-llama/llama-3.3-70b-instruct:free`, `qwen/qwen3-235b-a22b:free`)

```bash
cp .env.example .env
```
Edit `.env`:
```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your_actual_gemini_api_key
LLM_MODEL=gemini-3.5-flash-lite
MAX_RESEARCH_ITERATIONS=3
```
*(Alternatively, select your provider and paste your API key directly into the Streamlit Web UI sidebar at runtime.)*

---

## 💻 Running the Agent

### Option A: Interactive Streamlit Web UI (Recommended for Demo)
```bash
python -m streamlit run app.py
```
- Watch live node transitions (`planner` -> `researcher` -> `execute_tools` -> `responder`) stream in real time.
- Switch between or create **SQLite-persisted conversation threads** in the sidebar.
- Toggle **"Simulate Web Search Outage (504)"** in the sidebar to test graceful error recovery live.
- Upload additional `.md` or `.txt` files directly into `knowledge_base/`.

### Option B: Interactive Terminal CLI
```bash
# Start interactive multi-turn session persisted under `demo-session`
python cli.py --thread-id demo-session

# Single-shot research query
python cli.py --thread-id demo-session --query "What are the key enterprise AI initiatives in Malaysia?"

# Test graceful error handling from CLI
python cli.py --simulate-error --query "Research Malaysia National AI Office NAIO initiatives"
```

### Running Automated Tests
All unit and integration tests run deterministically offline (using a mock `BaseChatModel` + temporary SQLite checkpointer):
```bash
python -m pytest -v
```

---

## 📄 Documentation
- **[1–2 Page Technical Write-Up (`docs/TECHNICAL_WRITEUP.md`)](docs/TECHNICAL_WRITEUP.md)** — Graph architecture diagram, design decisions & trade-offs, future improvements, and key engineering challenge solved.
- **[Demo Walkthrough Guide (`docs/DEMO_GUIDE.md`)](docs/DEMO_GUIDE.md)** — Structured multi-turn scenario showcasing multi-tool calls, persistent memory, and fault tolerance.
