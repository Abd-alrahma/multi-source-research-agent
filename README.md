# ResearchFlow AI — Multi-Source Research Agent

A lightweight, local research workspace built with Python, LangGraph, and Streamlit. It answers questions by querying three sources concurrently — **LLM background knowledge**, **Tavily web search**, and a **local SQLite FTS5 document archive** — then synthesizes a cited answer while maintaining conversation context with a rolling summary, real-time execution monitoring, and structured rotating logs.

## Architecture

```mermaid
flowchart TD
    S([START]) --> M[check_memory]
    M -->|Over threshold| SM[summarize_memory]
    M -->|Within budget| Q[prepare_query]
    SM --> Q
    Q --> L[llm_research]
    Q --> W[web_search]
    Q --> A[archive_search]
    L --> G[aggregate]
    W --> G
    A --> G
    G --> F[generate_answer]
    F --> U[update_history]
    U --> E([END])
```

- **Parallel execution**: `llm_research`, `web_search`, and `archive_search` fan out from `prepare_query` and fan in to `aggregate`.
- **Memory**: Session state is stored in `InMemorySaver` keyed by `thread_id`. When estimated tokens (`summary + messages`) exceed `MEMORY_SUMMARY_THRESHOLD`, older messages are summarized and removed via `RemoveMessage`.
- **Local archive**: `.pdf`, `.txt`, and `.md` files in `archive/` are indexed into SQLite FTS5 (`data/archive.db`) using BM25 ranking (with a standard-library word-overlap fallback if FTS5 is unavailable).
- **Dashboard & Logging**: `app.py` streams LangGraph updates and thread-safe node lifecycle events into ResearchFlow AI's dark-navy dashboard, while `logger.py` writes sanitized JSON Lines to `logs/research_agent.log` and `logs/errors.log`.

## Windows Setup (PowerShell)

```powershell
# Using Python 3.10+ (tested on Python 3.10.8)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Tested direct dependency versions:
- `langgraph==1.2.25`
- `langchain-groq==1.1.3`
- `requests==2.34.2`
- `pypdf==7.3.1`
- `python-dotenv==1.2.4`
- `streamlit==1.65.0`

## Configuration

Copy `.env.example` to `.env` and fill in your credentials and model limits:

```powershell
Copy-Item .env.example .env
```

Required for live chat:
- `GROQ_API_KEY`: Your Groq API key.
- `LLM_MODEL`: Exact model ID available in your Groq account.
- `MODEL_CONTEXT_TOKENS`: Context window of that model (must satisfy `MEMORY_BUDGET_TOKENS + MAX_OUTPUT_TOKENS <= MODEL_CONTEXT_TOKENS`).
- `TAVILY_API_KEY`: Your Tavily API key (if omitted, web search returns an `error` status and the agent continues with archive + LLM).

Optional logging & UI settings (defaults shown in `.env.example`):
- `LOG_LEVEL=INFO`, `LOG_DIR=logs`, `LOG_MAX_BYTES=5242880`, `LOG_BACKUP_COUNT=3`, `LOG_CONTENT_ENABLED=false`
- `UI_MAX_LOG_RECORDS=200`, `MAX_UPLOAD_SIZE_MB=20`

## Usage

### Streamlit Dashboard (ResearchFlow AI)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Features:
- **Research**: Chat workspace with Arabic/English support, suggested questions, live parallel source cards (`LLM Knowledge`, `Web Research`, `Archive Research`), and live LangGraph execution visualization.
- **Sources**: Dedicated Source Explorer separating Web, Archive, and unverified LLM background knowledge.
- **Memory**: Token budget progress bar, rolling summary viewer, summarization counts, and estimated vs. provider-reported token usage.
- **Performance**: Real node durations, branch overlap timeline, and estimated parallel speedup.
- **Archive**: Safe multi-file upload (`.pdf`, `.txt`, `.md`), duplicate detection, and on-demand index rebuilding.
- **Logs**: Session-isolated JSON Lines viewer with level/node/request/text filters and `.jsonl` download.

### CLI Mode

1. Build or rebuild the local archive index:
   ```powershell
   .\.venv\Scripts\python.exe main.py --index
   ```
2. Start the interactive CLI:
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```
   - Type `/reset` to start a new conversation thread (`thread_id`).
   - Type `/exit` to quit.

## Offline Tests

Run the full offline test suite (uses `unittest.mock` and `streamlit.testing.v1.AppTest`, no API quota consumed):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Limitations

- Requires external APIs (Groq, Tavily) for LLM calls and web search; not fully offline.
- Local archive uses lexical BM25/FTS5 search (no semantic vector embeddings) and supports text-based PDFs, TXT, and MD only (scanned PDFs require external OCR).
- Conversation memory uses `InMemorySaver` and is not persisted across process restarts.
- Token estimation uses conservative UTF-8 byte length rather than a model-specific tokenizer.
- Sequential equivalent and parallel speedup in the Performance tab are estimates computed from measured branch durations rather than separate sequential benchmark runs.
