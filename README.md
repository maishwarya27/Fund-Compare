# FundCompare — Mutual Fund Comparison Platform

> *"Making mutual fund information easier to understand through transparent, factual, and source-based comparisons."*

FundCompare is a grounded, RAG-powered mutual fund comparison and Agentic AI Q&A web application built strictly over verified [Groww](https://groww.in) mutual fund scheme pages. Compare **2 or 3 funds side by side**, inspect structured metrics, charts, and Top 5 Holdings, ask multi-turn questions through the **Tool-Calling Agentic AI Assistant**, add custom Groww mutual fund URLs, and monitor automated weekly data refreshes.

---

## Key Features

- **Side-by-Side Fund Dashboard (`UI/index.html`)**
  - Select **2 to 3 verified Groww schemes** to compare NAV, AUM, Expense Ratio, Exit Load, Riskometer, Minimum SIP/Lump Sum, Fund Managers, 1Y/3Y/5Y Returns, and Python-computed metric differences (`Calculated Difference (Python)`).
  - Missing or disabled fields (such as `<5Y` returns or blocked lump-sum investments on HDFC Defence Fund) are preserved strictly as **`Not Available`**, never coerced to `0`.
  - Side-by-side **1Y / 3Y / 5Y Returns** & **Expense Ratio** bar charts plus expandable **Top 5 Holdings** (Company, Sector, Corpus %) cards.
- **Grounded RAG Comparison Engine (`src/phase4_retriever.py` – `src/phase6_guardrails.py`)**
  - Hybrid metadata-filtered retrieval combining **FastEmbed (`BAAI/bge-small-en-v1.5`) ONNX embeddings**, **ChromaDB**, and exact CSV truth lookup (`data/processed/funds_cleaned.csv`).
  - Summary generation via **Groq** (`openai/gpt-oss-20b` with `llama-3.1-8b-instant` and deterministic CSV fallback).
  - Pre-retrieval & post-LLM guardrails block buy/sell recommendations, ranking ("better/best"), future NAV/return predictions, external website queries, prompt injections, and unverified numbers.
- **Tool-Calling Agentic AI Assistant (`src/phase10_agent.py`)**
  - Interactive multi-turn Q&A assistant (`POST /api/agent`) equipped with 5 verified dataset tools (`list_loaded_funds`, `filter_and_suggest_funds`, `get_fund_details`, `semantic_search_funds`, `compute_metric_differences`).
  - Supports single-fund lookups, holdings searches, and criteria-based suggestions (e.g., lowest expense ratio or Moderate risk) with transparent tool-step traces and CSV fallback.
- **Custom Groww Dataset Link Manager (`src/phase11_custom_sources.py`)**
  - Dynamically validate, fetch, clean, and index additional `https://groww.in/mutual-funds/<scheme-slug>` pages via the UI or API (`POST /api/funds/add-link`, `POST /api/funds/remove-link`), filling Slot 5 or adding Slot 6+.
- **Weekly Automated Scheduler (`src/phase9_scheduler.py` & `.github/workflows/refresh_data.yml`)**
  - Cron schedule (`30 7 * * 0`, weekly) plus on-demand **Manual Refresh** (`POST /api/scheduler/refresh`) with safe staging, change detection (skipping re-embedding when unchanged), and last-valid-data preservation if a fetch fails.

---

## Default Dataset (Verified Groww Schemes)

| Slot | Fund ID | Scheme Name | Status |
| :--- | :--- | :--- | :--- |
| 1 | `hdfc-defence-fund-direct-growth` | HDFC Defence Fund Direct Growth | Loaded (`Min Lump Sum` & `5Y Return`: `Not Available`) |
| 2 | `hdfc-equity-fund-direct-growth` | HDFC Flexi Cap Direct Plan Growth *(aka HDFC Equity Fund)* | Loaded |
| 3 | `hdfc-mid-cap-fund-direct-growth` | HDFC Mid Cap Fund Direct Growth | Loaded |
| 4 | `hdfc-short-term-fund-direct-plan-growth` | HDFC Short Term Fund Direct Plan Growth | Loaded |
| 5 | — | Mutual Fund 5 — URL Pending | Excluded by default *(supplied URL duplicates Slot 4; fillable via Custom Link)* |

---

## Project Structure

```text
Fund/
├── UI/
│   ├── index.html                    # Dark-mode web dashboard, Agentic AI chat & custom link manager
│   └── bg-theme.jpg                  # Subtle background theme asset served at /static/bg-theme.jpg
├── src/
│   ├── config.py                     # Paths, env settings, constants, atomic safe_replace()
│   ├── phase1_data_loader.py         # Groww __NEXT_DATA__ fetcher, cleaner, deduplicator -> CSV
│   ├── phase2_chunker.py             # 9-section structured document builder -> JSONL
│   ├── phase3_vector_store.py        # FastEmbed + persistent ChromaDB builder & cold-start check
│   ├── phase4_retriever.py           # Hybrid metadata-filtered resolver + ChromaDB + CSV lookup
│   ├── phase5_generator.py           # Groq comparison summary generator + CSV fallback
│   ├── phase6_guardrails.py          # Pre-retrieval & post-LLM guardrails + freshness checks
│   ├── phase9_scheduler.py           # Staged weekly refresh, diffing, and failure preservation
│   ├── phase10_agent.py              # Multi-step tool-calling Agentic AI assistant
│   ├── phase11_custom_sources.py     # Add/remove custom Groww fund URLs beyond the default 5 slots
│   └── server.py                     # Flask app serving UI & JSON REST APIs
├── data/
│   ├── raw/                          # Cached Groww HTML snapshots
│   ├── processed/                    # funds_cleaned.csv & fund_chunks.jsonl
│   ├── chroma/                       # Persisted ChromaDB vector store
│   ├── scheduler_status.json         # Latest scheduler telemetry & logs
│   ├── sources_and_credits.txt       # Groww source attribution & dates
│   └── validation_report.json        # Schema & deduplication validation report
├── tests/                            # Automated unit, E2E, UX, scheduler, agent, custom-link & 25-case eval tests
├── .github/workflows/refresh_data.yml
├── .env.example
├── render.yaml
├── Procfile
├── requirements.txt
└── runtime.txt
```

---

## Quickstart (Local Setup)

1. **Clone the repository**
   ```bash
   git clone https://github.com/maishwarya27/Fund-Compare.git
   cd Fund-Compare
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   Copy `.env.example` to `.env` and add your free-tier Groq API key:
   ```bash
   cp .env.example .env
   ```
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=openai/gpt-oss-20b
   GROQ_FALLBACK_MODEL=llama-3.1-8b-instant
   GROQ_TEMPERATURE=0.2
   GROQ_MAX_TOKENS=500
   GROQ_TIMEOUT_SECONDS=20
   EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
   CHROMA_COLLECTION=mutual_funds
   SESSION_TTL_MINUTES=30
   ```

5. **Run the Flask web server**
   ```bash
   python -m src.server
   ```
   Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves `UI/index.html` |
| `GET` | `/api/health` | Health check & cold-start ChromaDB readiness |
| `GET` | `/api/funds` | Returns loaded schemes, pending duplicate slots, and timestamps |
| `POST` | `/api/funds/add-link` | Fetches, validates, and indexes a custom Groww mutual fund URL |
| `POST` | `/api/funds/remove-link` | Removes a custom-added URL and re-syncs CSV & ChromaDB |
| `POST` | `/api/compare` | Runs pre-checks -> Phase 4 retrieval -> Phase 5 Groq -> Phase 6 guardrails |
| `POST` | `/api/agent` | Multi-step tool-calling Agentic AI Q&A with conversation history |
| `GET` | `/api/scheduler/status` | Returns scheduler cadence, health, slots, and recent log |
| `POST` | `/api/scheduler/refresh` | Triggers live or cached Phase 9 staged refresh |

---

## Testing & Verification

Run the full automated verification suite (`pytest`):

```bash
pytest -v
```

- Covers Data Accuracy, Retrieval Quality, System Reliability, Guardrail Enforcement (`tests/test_evaluation_25_cases.py`), Agentic AI tool calls (`tests/test_phase10_agent.py`), Custom Link management (`tests/test_phase11_custom_links.py`), Scheduler diff/rollback (`tests/test_phase9_scheduler.py`), UX checks (`tests/test_phase8_ux.py`), and Flask E2E routes (`tests/test_phase7_to_11_e2e.py`).
- Full suite status: **`98 passed`** (`0 failed`).

---

## Deployment (Render Free Tier)

Ready for deployment via [`render.yaml`](render.yaml) and [`Procfile`](Procfile) using lightweight ONNX embeddings (`fastembed`, no PyTorch):

```bash
gunicorn src.server:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120
```

Set `GROQ_API_KEY` in the Render environment settings before deploying.

---

## Disclaimer

This application is built strictly for **educational and informational mutual fund comparison** based on loaded Groww scheme pages. **We are suggesting relevant mutual funds matching your query criteria for exploration, but we are not advising you to buy them. Not investment advice.** Always verify financial details independently before making investment decisions.
