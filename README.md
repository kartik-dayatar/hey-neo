# 🤖 Hey Neo — Your Linux System Assistant

> **"What's installed? What's running? What does this error mean?"**  
> Neo knows your machine better than you do.

---

## 🎯 Overview

**Hey Neo** is an agentic RAG (Retrieval-Augmented Generation) assistant built for Linux power users. It combines **local vector search** (Qdrant + Ollama embeddings + FastEmbed BM25) over snapshots of your machine with **Gemini** tool-calling reasoning, **live read-only command execution** (with user approval and audit logging), and **web search fallback**.

Neo is purpose-built to answer questions about *your* specific machine:

- *"Is Node.js installed and which version?"*
- *"What GPU do I have and is the driver loaded?"*
- *"Which Python virtual envs do I have under conda?"*
- *"What services are currently running?"*
- *"How much disk space is free right now?"* ← live read-only command execution (with approval)
- *"What's the latest stable kernel version?"* ← web fallback

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────┐
│   Query Rewriter (optional) │  qwen2.5:1.5b via Ollama (local)
│   rewrite_query()           │  Normalizes, denoises, clarifies intent
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│   Agentic Loop              │  Google Gemini (gemini-3.5-flash-lite + fallbacks)
│   build_agent()             │  LangChain create_agent + retry & fallback middleware
└──────┬──────────────────────┘
       │
       ├──► 1. bm25_search_tool       →  Qdrant BM25_search     (sparse/keyword)
       ├──► 2. similarity_search_tool →  Qdrant Similarity_search (dense/semantic)
       ├──► 3. package_search_tool    →  Qdrant packages          (dense/semantic)
       ├──► 4. article_search_tool    →  Qdrant Similarity_search (ingested web articles)
       ├──► 5. web_search_tool        →  Tavily API               (web fallback)
       ├──► 6. deep_web_search        →  Tavily + BeautifulSoup   (full-article scraping)
       └──► 7. command_execution      →  Local shell (read-only, approval-gated, audited)
```

### Tool Priority & Retrieval Strategy

| Priority | Tool | Backend / Index | Method | Best For |
|---|---|---|---|---|
| 1 | `bm25_search_tool` | Qdrant `BM25_search` | Sparse (`Qdrant/bm25`) | Exact package, library, path, or conda/pip env lookups |
| 2 | `similarity_search_tool` | Qdrant `Similarity_search` | Dense (`mxbai-embed-large`) | Hardware, services, network, Docker, system specs |
| 3 | `package_search_tool` | Qdrant `packages` | Dense (`mxbai-embed-large`) | Semantic APT package discovery |
| 4 | `article_search_tool` | Qdrant `Similarity_search` | Dense (`mxbai-embed-large`) | Locally ingested web articles & guides |
| 5 | `web_search_tool` | Tavily API | Web search | External / up-to-date facts when local tools fall short |
| 6 | `deep_web_search` | Tavily + BeautifulSoup | Web search + scraping | In-depth tutorials, guides, detailed explanations |
| 7 | `command_execution` | Local subprocess | Read-only shell | Live system state (disk, memory, processes, versions) |

The agent enforces a strict **local-first, web-last** order, and `command_execution` enforces single read-only commands (no pipes, chaining, or redirects) with explicit terminal approval and logging to `command_audit.log`.

---

## 📁 Project Structure

```
hey-neo/
│
├── ui.py                    # Immersive Rich terminal UI (Matrix intro, two-phase streaming, approval prompts)
├── main.py                  # Plain-text REPL mode (no Rich UI — ideal for SSH/piping/scripting)
├── agents.py                # LangChain create_agent setup with Gemini + retry & fallback middleware
├── tools.py                 # @tool definitions, query rewriter (Ollama), safe command_execution
├── retrival.py              # Low-level Qdrant retrieval functions (BM25, dense, packages, articles)
│
├── ingest/                  # Ingestion scripts
│   ├── bm25_ingest.py       # Parses package/env/shell snapshots → BM25_search
│   ├── similarity_ingest.py # Parses hardware/system snapshots → Similarity_search + packages
│   ├── article_ingest.py    # Scrapes & ingests web articles → Similarity_search
│   └── ingest_chat.py       # Vectorizes chat turns/sessions → chat_history
│
├── docs/                    # Raw system snapshot files (your machine's data)
│   ├── apt_packages.txt     # dpkg -l output
│   ├── apt_manual.txt       # apt-mark showmanual output
│   ├── python_packages.txt  # pip list output
│   ├── flatpak_packages.txt # flatpak list output
│   ├── conda_info.txt       # conda info output
│   ├── shell_config.txt     # ~/.bashrc or ~/.zshrc
│   ├── hardware_info.txt    # inxi / lshw output
│   ├── system_info.txt      # uname, lsb_release, etc.
│   ├── services.txt         # systemctl list-units output
│   ├── network_info.txt     # ip a, ss output
│   ├── docker_info.txt      # docker ps, images output
│   ├── ollama_info.txt      # ollama list output
│   └── projects_info.txt    # Local projects summary
│
├── RAG_evalution.ipynb      # LangSmith RAG evaluation notebook (LLM-as-a-judge)
├── pyproject.toml           # Project metadata & dependencies (uv / pip)
├── requirements.txt         # Pinned dependencies
├── .env                     # API keys & LangSmith config (not committed)
└── agent.md                 # Development notes / learning tracker
```

---

## ⚙️ Prerequisites

### 1. Python 3.12+
Requires Python `>=3.12` (see [pyproject.toml](pyproject.toml)).

### 2. Ollama (Local Embeddings & Query Rewriter)
Install [Ollama](https://ollama.com) and pull the required local models:

```bash
# Embedding model (1024-dim, used for semantic search & chat/article ingestion)
ollama pull mxbai-embed-large:latest

# Query rewriter (fast, lightweight)
ollama pull qwen2.5:1.5b
```

### 3. Qdrant (Vector Database)
Run Qdrant locally via Docker:

```bash
docker run -d -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
```

Qdrant will be available at `http://localhost:6333`.

### 4. Environment Variables (`.env`)
Create a `.env` file in the project root with your keys:

```env
GEMINI_API_KEY=your-gemini-api-key
TAVILY_API_KEY=tvly-your-tavily-key

# Optional: LangSmith tracing & evaluation
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=hey-neo
```

---

## 🚀 Setup & Installation

Using `uv` (recommended) or `pip`:

```bash
# 1. Clone the repo
git clone https://github.com/kartik-dayatar/hey-neo.git
cd hey-neo

# 2. Install dependencies
uv sync
# OR with pip:
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure .env (see Prerequisites above)

# 4. Populate docs/ with your system snapshots (see below)

# 5. Run ingestion
python -m ingest.bm25_ingest
python -m ingest.similarity_ingest
```

---

## 📸 Populating `docs/` — Your System Snapshots

Neo's local knowledge comes from snapshots of your machine stored in `docs/`:

```bash
dpkg -l > docs/apt_packages.txt
apt-mark showmanual > docs/apt_manual.txt
pip list > docs/python_packages.txt
flatpak list > docs/flatpak_packages.txt
conda info && conda env list > docs/conda_info.txt
cat ~/.bashrc > docs/shell_config.txt
inxi -Fxz > docs/hardware_info.txt
uname -a && lsb_release -a > docs/system_info.txt
systemctl list-units --type=service --state=running > docs/services.txt
ip a && ss -tulnp > docs/network_info.txt
docker ps && docker images > docs/docker_info.txt
ollama list > docs/ollama_info.txt
```

---

## 💬 Usage

### Immersive Terminal UI (Recommended)
```bash
python ui.py
```
- Features a Matrix-decode intro animation, two-phase streaming (live thinking/tool-call trace panel + streaming Markdown answer), interactive approval prompts for `command_execution`, and session stats.
- Run a visual demo without API calls:
  ```bash
  python ui.py --mock
  ```

### Plain-Text Mode
```bash
python main.py
```
- Minimal REPL without Rich animations or panels — useful for piping, scripting, or low-bandwidth SSH sessions.
- Prompts on exit to optionally save the chat session into Qdrant's `chat_history` collection.

---

## 🔍 Ingestion & Evaluation

- **BM25 Sparse Index (`ingest/bm25_ingest.py`):** Embeds package/path/shell items with `fastembed` (`Qdrant/bm25`) into the `BM25_search` collection.
- **Dense Semantic Indexes (`ingest/similarity_ingest.py`):** Splits system snapshot files by `=== SECTION ===` headers and embeds with `mxbai-embed-large:latest` (1024-dim) into `Similarity_search` and `packages`.
- **Web Article Ingestion (`ingest/article_ingest.py`):** Scrapes and chunks technical web articles into `Similarity_search` for `article_search_tool`.
- **Chat History Ingestion (`ingest/ingest_chat.py`):** Vectorizes conversation turns into the `chat_history` collection.
- **RAG Evaluation (`RAG_evalution.ipynb`):** Uses LangSmith datasets and LLM-as-a-judge evaluation to benchmark answer correctness.

---

## 🧰 Tech Stack

| Component | Technology |
|---|---|
| Agent LLM | Google Gemini (`gemini-3.5-flash-lite` + fallbacks via `langchain-google-genai`) |
| Query Rewriter | `qwen2.5:1.5b` via Ollama (`langchain-ollama`) |
| Dense Embeddings | `mxbai-embed-large:latest` via Ollama (1024-dim) |
| Sparse Embeddings | `Qdrant/bm25` via `fastembed` |
| Vector DB | Qdrant (local Docker) |
| Web Search & Scraping | Tavily API + BeautifulSoup4 |
| Agent Framework | LangChain 1.x (`create_agent`, retry & fallback middleware) |
| Observability & Eval | LangSmith |
| Terminal UI | Rich |
| Language | Python 3.12+ |
