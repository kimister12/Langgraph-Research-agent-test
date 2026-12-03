# 🔬 LangGraph Research Assistant Agent

A Python AI research assistant built with **LangGraph** and **Streamlit**.

Instead of guessing an answer in one shot, this assistant breaks down your question, searches multiple sources (**web search**, **local documents**, and **academic papers**), remembers your chat history in **SQLite**, and includes clickable sources (`[1]`, `[2]`, ...) in its answers.

🌐 **Try it online:** [langgraph-research-agent-test.streamlit.app](https://langgraph-research-agent-test.streamlit.app/)

---

## What It Can Do

- **Multi-step research:** Plans what to search before answering instead of replying blindly.
- **3 built-in tools:**
  1. **Web Search** (`web_search`) — searches DuckDuckGo (and uses Wikipedia as a backup).
  2. **Local Document Search** (`retrieve_local_documents`) — searches `.md` and `.txt` notes inside `knowledge_base/` (you can also upload your own files in the sidebar).
  3. **Academic Paper Search** (`arxiv_paper_search`) — searches ArXiv (with OpenAlex as a backup) for research papers.
- **Remembers past messages:** Saves each chat thread in a local SQLite database (`data/checkpoints.sqlite`), so you can ask follow-up questions or switch between saved chats anytime.
- **Shows sources:** Keeps track of every link and file used and lists them at the bottom of the answer.
- **Handles errors safely:** If a search tool times out or fails, the app catches the error instead of crashing and switches to another working tool.
- **100% Free-Tier AI Models:** Works with free API keys from **Google Gemini** (`gemini-4-hydrogen`, `gemini-4-neon`, `gemini-3.8-flash`), **Groq**, or **OpenRouter**.

---

## How It Works (LangGraph Flow)

```mermaid
flowchart TD
    START([User Question]) --> PLANNER["1. Planner<br/>Decides if search is needed"]

    PLANNER -- "Needs new info" --> RESEARCHER["2. Researcher<br/>Picks which tools to call"]
    PLANNER -- "Follow-up from chat memory" --> RESPONDER["4. Responder<br/>Writes final answer with sources"]

    RESEARCHER -- "Tool call needed<br/>(under max rounds)" --> TOOLS["3. Tool Executor<br/>Runs tools & saves sources"]
    TOOLS -- "Returns results or error note" --> RESEARCHER

    RESEARCHER -- "Enough info gathered" --> RESPONDER
    RESPONDER --> END([Saved to SQLite])
```

1. **Planner (`src/nodes.py`):** Reads your question and chat history. If it is a new topic, it creates short search queries. If it is a follow-up (like *"turn that into a table"*), it skips searching and goes straight to the Responder.
2. **Researcher (`src/nodes.py`):** Chooses which tool(s) to call based on the plan.
3. **Tool Executor (`src/nodes.py`):** Runs the tools, saves returned links/documents into the source list, and catches any errors cleanly.
4. **Responder (`src/nodes.py`):** Writes the final Markdown answer with numbered citations (`[1]`, `[2]`) and a `### Sources` list.

---

## Project Files

```text
├── app.py                  # Streamlit web app
├── cli.py                  # Terminal / command-line version
├── requirements.txt        # Python packages needed
├── .env.example            # Example config file for API keys
├── src/
│   ├── config.py           # Loads .env settings and folder paths
│   ├── state.py            # Shared graph state + source deduplication
│   ├── tools.py            # Web search, local BM25 doc search, and paper search
│   ├── llm_providers.py    # Free-tier Gemini, Groq, and OpenRouter wrappers
│   ├── nodes.py            # Planner, researcher, tool executor, and responder
│   └── graph.py            # Connects the LangGraph workflow + SQLite memory
├── knowledge_base/         # Sample .md notes used by the local document tool
├── docs/
│   └── TECHNICAL_WRITEUP.md # 1–2 page architecture & design notes
└── tests/
    └── test_agent.py       # Offline pytest tests
```

---

## How to Run Locally (Beginner Guide)

### Step 1: Download the project
```bash
git clone https://github.com/kimister12/Langgraph-Research-agent-test.git
cd Langgraph-Research-agent-test
```

### Step 2: Create a virtual environment and install packages
```bash
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1

# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Step 3: Get a free API key
You can use **any one** of these free providers (no credit card required):
- **Google Gemini:** [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
- **Groq:** [console.groq.com/keys](https://console.groq.com/keys)
- **OpenRouter:** [openrouter.ai/keys](https://openrouter.ai/keys)

Either paste your key directly into the **left sidebar** after starting the app, OR save it in a `.env` file:
```bash
cp .env.example .env
```
Then open `.env` and add your key:
```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your_key_here
LLM_MODEL=gemini-4-hydrogen
```

### Step 4: Start the app

**Web App (Recommended):**
```bash
python -m streamlit run app.py
```

**Terminal / CLI Version:**
```bash
python cli.py --thread-id my-chat
```

**Run Automated Tests (no API key needed):**
```bash
python -m pytest -v
```

---

## Extra Docs
- [Technical Write-Up (`docs/TECHNICAL_WRITEUP.md`)](docs/TECHNICAL_WRITEUP.md) — explains the architecture, design trade-offs, future ideas, and a bug I solved while building it.
