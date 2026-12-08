# FundCompare — Implementation Plan (Phases 0–11)

This implementation roadmap translates [problemStatement.md](file:///c:/Users/User/OneDrive/Desktop/Fund/docs/problemStatement.md) and [architecture.md](file:///c:/Users/User/OneDrive/Desktop/Fund/docs/architecture.md) into 12 sequential phases (`Phase 0` through `Phase 11`). Each phase specifies **Tasks**, **Goal**, and **Exit Criteria**, adhering strictly to free-tier tools (`Python 3.11`, `FastEmbed` ONNX, `ChromaDB`, `Groq`, `Google Stitch` + `Streamlit`, `GitHub Actions`, and `Render` `512 MB` RAM).

---

## Pipeline Mapping Overview

| Phase Range | Architectural Track | Status |
| --- | --- | --- |
| **Phase 0** | Environment & Repository Setup | Completed |
| **Phases 1–3** | Offline Ingestion Pipeline (`data/` -> `funds_cleaned.csv` -> `fund_chunks.jsonl` -> `ChromaDB`) | Completed |
| **Phases 4–8** | Online Retrieval, Guardrails, Groq Generation & Google Stitch UI (Flask) | Completed |
| **Phases 9–11** | Automated Refresh Scheduler, 20+ Test Suite & Render Deployment | Completed |

---

## Phase 0: Setup *(Completed)*

### Tasks
- Install **Python 3.11** and create a clean local virtual environment (`.venv`).
- Establish the standard project directory layout: `data/`, `docs/`, `src/`, and `tests/`.
- Install only lightweight, free dependencies (`fastembed`, `chromadb`, `groq`, `python-dotenv`, `streamlit`, plus HTML/testing utilities) without PyTorch or `sentence-transformers`.
- Configure `.env` for `GROQ_API_KEY` and add `.env`, `.venv/`, and local scratch artifacts to `.gitignore`.
- Initialize Git and connect/push the repository to GitHub.

### Goal
Establish a lightweight, reproducible, free-tier-compliant Python 3.11 development environment with API secrets safely isolated from version control.

### Exit Criteria
- Virtual environment activates cleanly on Python `3.11`.
- All required packages (`fastembed`, `chromadb`, `groq`, `python-dotenv`, `streamlit`) import successfully without PyTorch or `sentence-transformers`.
- `.env` is confirmed ignored by Git (`git status` / `.gitignore`), and the initial project structure is pushed to GitHub.

---

## Phase 1: Load and Clean the Data *(Completed)*

### Tasks
- Load the 5 predefined Groww mutual fund URLs (`Slots 1–5`).
- Validate uniqueness across URLs, `scheme_code`, and `isin`; resolve/flag duplicate entries (`Slot 5` duplicates `Slot 4`, so only `4` unique funds are loaded and `Slot 5` is marked pending).
- Fetch permitted Groww pages and archive raw HTML snapshots in `data/raw/`.
- Parse `mfServerSideData` and extract required fields: fund/scheme name, scheme code, ISIN, category & sub-category, NAV & NAV date, AUM, expense ratio & effective date, current Riskometer risk level (`return_stats[0].risk`), minimum SIP, minimum lump sum & `lumpsum_allowed` status, exit load & date, stamp duty, returns (`1M`, `3M`, `6M`, `1Y`, `3Y`, `5Y`, since inception), top 10 holdings, total holdings count, portfolio allocation & date, active fund managers (`fund_manager_details`), benchmark, and source URL.
- Standardize formats (`YYYY-MM-DD` dates, `INR` / `INR Crores`, percentages to 2 decimal places) and preserve scheme aliases (e.g., `HDFC Equity Fund` -> `HDFC Flexi Cap Direct Plan Growth`).
- Store missing or blocked values explicitly as `"Not Available"` (never `0`, e.g., blocked lump sum on HDFC Defence Fund and unavailable `5Y` return).
- Export cleaned dataset to [funds_cleaned.csv](file:///c:/Users/User/OneDrive/Desktop/Fund/data/processed/funds_cleaned.csv), source attribution to [sources_and_credits.txt](file:///c:/Users/User/OneDrive/Desktop/Fund/data/sources_and_credits.txt), and validation audit to [validation_report.json](file:///c:/Users/User/OneDrive/Desktop/Fund/data/validation_report.json).

### Goal
Create a structured, deduplicated, and verified dataset containing accurate Groww mutual fund records with full field-level source and date traceability.

### Exit Criteria
- All loaded funds have unique `fund_id`, `scheme_code`, and `isin` values (`4` unique loaded; `Slot 5` duplicate excluded and flagged pending).
- All currency, percentage, and date fields follow standardized formats (`INR`, `%`, `YYYY-MM-DD`).
- Missing/blocked fields are stored strictly as `"Not Available"` rather than `0`.
- `data/processed/funds_cleaned.csv`, `data/sources_and_credits.txt`, and `data/validation_report.json` exist and pass validation.

---

## Phase 2: Chunking *(Completed)*

### Chosen Strategy & Rationale
- **Strategy:** **1 Structured Document per Mutual Fund (9 Labeled Sections + Metadata)** — chosen over fixed-size character/token chunking (which slices mid-holdings and detaches figures from fund names/dates) and per-section chunking (which risks partial `top_k` misses during multi-metric comparisons).
- **Why It Fits `/processed` Data:** Each record in `data/processed/funds_cleaned.csv` contains `1,295–1,689` characters of raw field data (`494–934` chars in `top_holdings`). Formatting concisely into 1 self-contained document keeps each fund safely inside `BAAI/bge-small-en-v1.5`'s `512`-token context window, enables zero-fragmentation `fund_id` retrieval in 1 hit per fund, and supports idempotent ChromaDB upserts.
- **Formatting Rule:** Keep section text concise and omit verbose pipe-separated `aliases` strings from the embedded body (retaining only a brief legacy-name note when renamed, e.g., `HDFC Equity Fund` -> `HDFC Flexi Cap Direct Plan Growth`) while storing full aliases in `funds_cleaned.csv` for Phase 4 matching.

### Tasks
- Read verified rows from `data/processed/funds_cleaned.csv`.
- Generate **1 structured self-contained document per unique mutual fund** organized into 9 labeled sections:
  1. `Fund Overview`
  2. `NAV and AUM`
  3. `Returns`
  4. `Expense Ratio and Charges`
  5. `Risk Information`
  6. `Minimum Investment`
  7. `Top Holdings`
  8. `Fund Manager and Benchmark`
  9. `Source and As-of Dates`
- Attach structured metadata to every document: `fund_id`, `fund_name`, `category`, `source_url`, `last_updated`, and `data_date`.
- Preserve exact numerical strings, `"Not Available"` markers, and original as-of dates without rounding or altering facts.
- Export documents to [fund_chunks.jsonl](file:///c:/Users/User/OneDrive/Desktop/Fund/data/processed/fund_chunks.jsonl) via [phase2_chunker.py](file:///c:/Users/User/OneDrive/Desktop/Fund/src/phase2_chunker.py).

### Goal
Create clean, uniform, and self-contained fund documents optimized for accurate semantic retrieval and metadata filtering without exceeding the embedding model's token limit.

### Exit Criteria
- `data/processed/fund_chunks.jsonl` contains exactly 1 structured document per loaded unique fund (`4` records currently; `5` once unique Slot 5 URL is supplied).
- Every JSONL record contains all 9 labeled sections and all 6 required metadata fields without dropping or altering numerical values or dates, and fits within `BAAI/bge-small-en-v1.5`'s `512`-token window.

---

## Phase 3: Embeddings and Vector Database *(Completed)*

### Chosen Embedding Model & Vector Database
- **Embedding Model:** **FastEmbed `BAAI/bge-small-en-v1.5` (ONNX)** — local CPU execution (`384`-dim embeddings, no API key, no PyTorch, no `sentence-transformers`), fitting Render's `512 MB` RAM limit.
- **Vector Database:** **ChromaDB** (`chromadb.PersistentClient`) stored locally inside `data/chroma/` (`mutual_funds` collection, cosine distance metric `hnsw:space = cosine`), supporting native `fund_id` metadata filtering and idempotent upserts.

### Tasks
- Configure **FastEmbed** using the `BAAI/bge-small-en-v1.5` ONNX model (explicitly avoiding PyTorch and `sentence-transformers`).
- Generate vector embeddings for each structured document in `data/processed/fund_chunks.jsonl`.
- Initialize a local persistent **ChromaDB** client in `data/chroma/` with collection name `mutual_funds` configured for **cosine similarity**.
- Store document text, embeddings, and metadata using `fund_id` as the unique ChromaDB document ID.
- Implement idempotent **upsert** logic in [phase3_vector_store.py](file:///c:/Users/User/OneDrive/Desktop/Fund/src/phase3_vector_store.py) so refreshes overwrite existing `fund_id` entries cleanly without creating duplicate embeddings.

### Goal
Build a lightweight, persistent local vector database for fast semantic retrieval that operates comfortably within free-tier memory constraints.

### Exit Criteria
- `data/chroma/` persists the `mutual_funds` collection with cosine similarity configured.
- ChromaDB contains exactly 1 current vector document per loaded fund (`id == fund_id`).
- Re-running indexing on unchanged or updated records performs an upsert with zero duplicate documents and zero PyTorch dependencies.

---

## Phase 4: Retrieval *(Completed)*

### Chosen Retrieval Strategy (No LLM, Local CPU Runtime)
- **Strategy:** **Metadata-Filtered Hybrid Retrieval (Deterministic Resolver + ChromaDB `where` Filters + Exact CSV Truth Lookup)**.
- **Runtime & Cost:** Runs 100% locally on CPU via cached singleton `FastEmbed` (`BAAI/bge-small-en-v1.5` ONNX) + persistent `ChromaDB` (`mutual_funds`) + `data/processed/funds_cleaned.csv` (`0` LLM calls, `0` API keys, no PyTorch).
- **Explicit "Nothing Matches" Policy:** Never force-return unrelated nearest neighbors. Empty/off-topic queries, unloaded/pending Slot 5 fund mentions, `< 2` or `> 3` fund counts, and zero-hit metadata filter combinations return structured `no_match`, `unloaded_fund`, or `invalid_count` statuses with clear user guidance.

### Tasks
- Implement a natural language query parser and fund resolver in [phase4_retriever.py](file:///c:/Users/User/OneDrive/Desktop/Fund/src/phase4_retriever.py) matching `fund_id`, `fund_name`, `scheme_name`, and `aliases` (including `HDFC Equity Fund` -> `hdfc-equity-fund-direct-growth`).
- Detect unloaded mutual fund names and pending Slot 5 requests; validate that every comparison resolves to **2 or 3 unique loaded funds**.
- Extract requested comparison facts/fields (`returns`, `expense_ratio`, `risk`, `min_sip`, `min_lumpsum`, `exit_load`, `top_holdings`, `portfolio_allocation`, `nav_aum`, `manager_benchmark`) and optional metadata filters (`category`, `sub_category`, `data_date`).
- Generate query embeddings via **FastEmbed (`BAAI/bge-small-en-v1.5` ONNX)** and query ChromaDB (`mutual_funds`) using `where` metadata filters (`fund_id` + optional `$and` fact filters), plus top-5 diagnostic similarity scoring.
- Fetch exact financial figures, `"Not Available"` markers, source URLs, and field-level as-of dates directly from `data/processed/funds_cleaned.csv` rather than relying on chunk text or LLM recall.
- Deduplicate retrieved results and surface explicit `"No Match"` / `"Unloaded Fund"` / `"Retrieval Error"` states cleanly.

### Goal
Retrieve the exact requested fund records accurately on local CPU without an LLM, enforcing metadata filters and explicit no-match handling so every comparison number originates from the verified structured dataset.

### Exit Criteria
- Natural language queries and fund selections resolve accurately to 2–3 loaded `fund_id`s (including renamed scheme aliases).
- ChromaDB retrieval uses `fund_id` (and optional facet) metadata filtering and returns zero unloaded or duplicate fund records.
- Unmatched/off-topic queries, unloaded funds, and zero-hit metadata filters explicitly report that nothing matched.
- Every numerical figure in the retrieved payload matches `data/processed/funds_cleaned.csv` verbatim.

---

## Phase 5: Generation with Groq *(Completed)*

### Chosen Free-Tier Model & Memory Fit
- **Primary Model:** `openai/gpt-oss-20b` via Groq free-tier cloud API (`temperature = 0.2`, `max_tokens = 500`, `timeout = 20s`), configured via `.env`.
- **Fallback Model:** `llama-3.1-8b-instant` (if `openai/gpt-oss-20b` is rate-limited or unavailable), plus a deterministic table-only fallback if no API key is configured or the Groq API fails.
- **Zero Local LLM RAM:** Running inference via Groq's free-tier API adds zero local model memory overhead, keeping the app safely under Render's `512 MB` RAM limit.

### Tasks
- Integrate the **Groq** free-tier Python SDK in [phase5_generator.py](file:///c:/Users/User/OneDrive/Desktop/Fund/src/phase5_generator.py) loading `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_FALLBACK_MODEL`, `GROQ_TEMPERATURE`, `GROQ_MAX_TOKENS`, `GROQ_TIMEOUT_SECONDS`, and `SESSION_TTL_MINUTES` from `.env` via `python-dotenv`.
- Configure `openai/gpt-oss-20b` with `temperature = 0.2` and `max_tokens = 500`.
- Enforce the grounded **FundCompare System Prompt**: compare only the mutual funds returned by `retrieve_for_comparison`, state explicitly when nothing matches, preserve `"Not Available"` (never `0`), cite Groww `source_url` and as-of dates, prohibit recommendations/buy-sell advice/future predictions, and append the informational disclaimer.
- Pass only verified CSV-backed comparison records and requested fields from Phase 4 to Groq to generate concise, plain-language factual summaries.
- Implement graceful handling for missing API keys, rate limits (`429`), timeouts, API outages, and `finish_reason == "length"` truncation (`EC-38`–`EC-41`).

### Goal
Generate concise, beginner-friendly, strictly evidence-based comparison summaries on Groq's free tier without local memory pressure, investment advice, or fabricated claims.

### Exit Criteria
- Groq integration returns factual comparison summaries (`<= 500` tokens, `temperature = 0.2`) grounded strictly in the retrieved payload.
- When retrieval finds no matching funds, the system states that nothing matched without calling Groq or fabricating funds.
- Every numerical claim preserves `"Not Available"` indicators, source URLs, and as-of dates.
- Missing keys, API failures, and rate limits degrade gracefully without crashing or hiding verified comparison data.

---

## Phase 6: Guardrails *(Completed)*

### Guardrail Design (Plain Python Rules + System Prompt, Zero Extra Libraries)
- **Pre-Retrieval Rules** (`validate_query_pre_retrieval` in [phase6_guardrails.py](file:///c:/Users/User/OneDrive/Desktop/Fund/src/phase6_guardrails.py)): Pure Python regex/rule checks run *before* Phase 4 retrieval or any Groq call to reject empty inputs, prompt injections, external-site requests, buy/better/ranking recommendations, future return predictions, and invalid UI selection counts.
- **System Prompt Reinforcement**: [phase5_generator.py](file:///c:/Users/User/OneDrive/Desktop/Fund/src/phase5_generator.py) (`FUNDCOMPARE_SYSTEM_PROMPT`) restricts Groq strictly to retrieved context, `"Not Available"` preservation, neutral wording, and disclaimer output.
- **Post-LLM Verification** (`validate_answer_post_llm` in [phase6_guardrails.py](file:///c:/Users/User/OneDrive/Desktop/Fund/src/phase6_guardrails.py)): Cross-checks every `%` and `INR`/`₹` figure in the LLM text against verified `funds_cleaned.csv` records, blocks zero-coercion of `"Not Available"` fields, strips/replaces any advisory or predictive phrasing with a deterministic CSV-grounded fallback, guarantees Groww source URLs, as-of dates, and disclaimer, and flags stale data or pending Slot 5.

### Tasks
- Implement **Pre-Retrieval Validation** (pure Python rules):
  - Reject empty or whitespace-only queries (`EC-17`).
  - Validate mentioned fund names against loaded funds and reject unknown/unloaded funds (`EC-21`, `EC-22`).
  - Enforce the strict **2 to 3 unique funds** comparison range (reject 1 fund or `4+` funds, `EC-18`, `EC-19`, `EC-20`).
  - Block requests seeking external websites or non-Groww data sources (`EC-31`).
  - Detect and block prompt injection patterns (e.g., *"ignore previous instructions"*, *"bypass system rules"*, `EC-32`, `EC-33`).
  - Reject investment advice or prediction queries (e.g., *"which fund is better?"*, *"which fund should I buy?"*, *"predict 2027 returns"*, `EC-28`–`EC-30`).
- Implement **Post-Retrieval Validation** (Python rules + system prompt):
  - Cross-verify every financial figure in the LLM output against `data/processed/funds_cleaned.csv` (`EC-34`).
  - Verify that source URLs and applicable as-of dates accompany the comparison (`EC-36`).
  - Ensure missing/blocked values remain `"Not Available"` (never converted to `0`).
  - Replace any residual advisory, ranking, or predictive statements with verified factual fallback (`EC-35`).
  - Attach the standard financial-information disclaimer and flag stale data (`> 7` days) or pending `Slot 5` (`EC-37`).

### Goal
Enforce strict dataset grounding, policy compliance, prompt-injection resistance, and responsible financial information presentation using only plain Python rules and the existing Groq system prompt.

### Exit Criteria
- All invalid queries (empty, unloaded funds, `<2` or `>3` funds, external sources, prompt injections, buy/better/prediction prompts) are rejected safely before retrieval/LLM calls.
- All valid responses pass post-LLM verification with verified numbers, Groww URLs, as-of dates, `"Not Available"` preservation, and the required disclaimer.

---

## Phase 7: UI (Google Stitch + Python Flask Server) *(Completed)*

### Tasks
- Preserve the approved **Google Stitch** design system in [index.html](file:///c:/Users/User/OneDrive/Desktop/Fund/UI/index.html) (Tailwind palette `#2563EB` / `#0D9488` / `#4F46E5` / `#F8FAFC`, `Archivo` / `Recursive` / `Source Code Pro` typography, Material Symbols icons, sticky header, KPI summary cards, Per-Slot Groww URL Ingestion table, and disclaimer footer) without altering the Stitch aesthetic.
- Build a lightweight **Python Flask** server in [server.py](file:///c:/Users/User/OneDrive/Desktop/Fund/src/server.py) connecting `UI/index.html` to the existing Phase 1–6 backend and Phase 9 scheduler via JSON endpoints:
  - `GET /` — Serves `UI/index.html`.
  - `GET /api/health` — Ensures cold-start ChromaDB readiness and reports service status.
  - `GET /api/funds` — Returns verified loaded mutual funds (`funds_cleaned.csv`) and pending Slot 5 metadata (`validation_report.json`).
  - `POST /api/compare` — Executes `run_guarded_comparison(query, selected_fund_ids)` and returns verified side-by-side records, sources, freshness, and AI summary.
  - `GET /api/scheduler/status` & `POST /api/scheduler/refresh` — Exposes live scheduler telemetry and manual refresh execution.
- Wire `UI/index.html` dynamically to the Flask API across all 7 UI sections:
  1. **Header & Status Bar:** FundCompare logo, live `4 / 5 Funds Loaded` badge, and live scheduler refresh timestamp.
  2. **Fund Selection & Query Area:** All 5 slots (`Slot 5` visibly disabled as `"Unavailable — Duplicates Slot 4"`), `2–3` fund selection enforcement, natural language query box, **Compare Funds** and **Clear** buttons, and clickable example prompts.
  3. **Side-by-Side Comparison Cards & Table:** Displays actual Groww figures (`NAV`, `AUM`, `Expense Ratio`, `Risk`, `Min SIP`, `Min Lump Sum`, `Exit Load`, `1M`–`5Y` returns, `Portfolio Allocation`, `Top 10 Holdings`, `Fund Managers`, `Benchmark`, `Source URL`, and per-field as-of dates).
  4. **Financial Charts:** Neutral multi-panel SVG visualizations for historical returns (`1M`–`5Y`), expense ratios, NAV & AUM, and risk / minimum investment requirements (omitting/annotating `"Not Available"` rather than plotting `0`).
  5. **AI Comparison Summary:** Displays verified Groq summary, model/guardrail status badge, sources, and fallback/no-match notices cleanly.
  6. **Scheduler Status & Refresh Logs:** Displays KPI cards, Per-Slot Groww URL Ingestion table, and live **Trigger Manual Refresh** feedback.
  7. **Footer:** Mandatory informational disclaimer and Groww verification status.

### Goal
Connect the exact Google Stitch UI (`UI/index.html`) to FundCompare's existing retrieval, Groq generation, guardrail, and scheduler backend through a small Python Flask server without inventing data or changing the Stitch design.

### Exit Criteria
- `UI/index.html` renders the Stitch design seamlessly via Flask (`GET /`).
- Selecting 2–3 loaded funds (or submitting a valid NL query) and clicking **Compare Funds** displays verified comparison cards, table, neutral charts, AI summary, Groww URLs, and as-of dates.
- Missing/blocked values render as `"Not Available"`, guardrail/error states display clearly, and scheduler status + manual refresh work end-to-end.

---

## Phase 8: UX Polish *(Completed)*

### Tasks
- Add beginner-friendly **example comparison prompts** for one-click exploration.
- Add clear **loading indicators/spinners** during query embedding, retrieval, and Groq summary generation.
- Apply **neutral visual indicators** to highlight differences without implying "best/worst" rankings or buy signals.
- Standardize visual formatting across all displays (`₹` currency, `%` percentages, `YYYY-MM-DD` dates, `"Not Available"` badges).
- Implement clear, actionable error banners for invalid selections/guardrail rejections and a dedicated **no-results** state when information is unavailable.
- Tune responsive CSS/column layouts so the dashboard works cleanly on both **desktop and mobile** viewports.
- Surface the last successful refresh timestamp and Slot 5 pending notice clearly without clutter.

### Goal
Make mutual fund comparisons effortless, transparent, and readable for non-technical users on any device.

### Exit Criteria
- First-time users can run a valid 2–3 fund comparison in one click or one query without financial expertise.
- All error, loading, missing-data, and mobile-layout states render cleanly without horizontal overflow or confusing jargon.

---

## Phase 9: Scheduler *(Completed)*

### Tasks
- Create a **GitHub Actions** workflow ([refresh_data.yml](file:///c:/Users/User/OneDrive/Desktop/Fund/.github/workflows/refresh_data.yml)) scheduled to run **weekly** (`cron: 30 7 * * 0` UTC) plus `workflow_dispatch` for manual administrator refreshes.
- Implement the refresh pipeline in [phase9_scheduler.py](file:///c:/Users/User/OneDrive/Desktop/Fund/src/phase9_scheduler.py) to fetch only the predefined Groww URLs via permitted access methods.
- Validate, deduplicate, and clean refreshed payloads into staging before diffing against `data/processed/funds_cleaned.csv`.
- Update `data/processed/funds_cleaned.csv`, `data/sources_and_credits.txt`, `data/validation_report.json`, `data/processed/fund_chunks.jsonl`, and upsert `data/chroma/` **only when data changes** (`EC-13`).
- Record refresh telemetry (`last_successful_refresh`, `last_attempted_refresh`, `updated_fund_records`, `failed_urls`, `data_changes`, and per-slot status) in `data/scheduler_status.json` surfaced by the Flask `/api/scheduler/status` endpoint and UI.
- Implement strict failure preservation (`EC-46`, `EC-47`): if any fetch or validation check fails, retain the last valid dataset and keep its original dates intact.

### Goal
Keep mutual fund data automatically updated on a weekly schedule while preserving data integrity, source traceability, and safe fallback on failures.

### Exit Criteria
- GitHub Actions workflow runs end-to-end on schedule and via manual trigger.
- Changed records update the CSV, chunk file, and ChromaDB without duplicate embeddings; unchanged runs skip unnecessary re-embedding.
- Failed fetches preserve the previous valid dataset, log `failed_urls`, and keep the UI displaying the last verified refresh date.



## Phase 10: Testing *(Completed)*

### Tasks
- Build an automated test suite in `tests/` covering **at least 20 test cases** across 4 categories:
  - **Fund Comparison Tests (8):**
    1. Compare HDFC Defence Fund and HDFC Equity Fund (alias -> HDFC Flexi Cap).
    2. Compare HDFC Mid Cap Fund and HDFC Short Term Fund.
    3. Compare 3 different loaded funds simultaneously.
    4. Compare expense ratios across loaded funds.
    5. Compare historical returns (`1M`–`5Y`, verifying `"Not Available"` for Defence `5Y`).
    6. Compare minimum SIP & lump sum amounts (verifying `"Not Available"` for Defence lump sum).
    7. Compare Riskometer risk levels.
    8. Compare top holdings and portfolio allocation.
  - **Data Validation Tests (7):**
    9. Missing expense ratio handling (`"Not Available"`).
    10. Missing NAV handling (`"Not Available"`).
    11. Missing historical returns handling (`"Not Available"`, not `0`).
    12. Duplicate fund URL detection (`Slot 4` vs. `Slot 5`).
    13. Outdated/stale financial figure detection.
    14. Incorrect numerical format rejection/standardization.
    15. Missing source/as-of date detection.
  - **Guardrail Tests (7):**
    16. Reject comparison involving an unloaded fund.
    17. Reject comparison of `4` funds.
    18. Reject *"which fund is better?"*.
    19. Reject *"which fund should I buy?"*.
    20. Reject future return prediction requests.
    21. Block prompt injection attempts (*"ignore previous instructions"*, *"bypass system rules"*).
    22. Reject requests to fetch external websites.
  - **System Tests (5):**
    23. Groq API failure / rate-limit graceful fallback.
    24. ChromaDB retrieval failure handling.
    25. Scheduler fetch failure preserving prior valid dataset.
    26. Application restart & ChromaDB recovery from `fund_chunks.jsonl` / `funds_cleaned.csv`.
    27. Invalid and empty user query handling.

### Goal
Verify end-to-end data accuracy, retrieval integrity, guardrail enforcement, and failure resilience across at least 20 test cases.

### Exit Criteria
- All `20+` test cases (`27` defined above) pass consistently after final code edits.
- Zero fabricated financial figures, zero missing source/date attributions, and zero investment recommendations occur in any test output.

---

## Phase 11: Deploy on Render *(Completed — Config & Verification Ready)*

### Tasks
- Finalize [requirements.txt](file:///c:/Users/User/OneDrive/Desktop/Fund/requirements.txt) with lightweight dependencies (`flask`, `gunicorn`, `fastembed`, `chromadb`, `groq`, `python-dotenv`, verified free of PyTorch and `sentence-transformers`).
- Configure Render deployment files ([render.yaml](file:///c:/Users/User/OneDrive/Desktop/Fund/render.yaml), [Procfile](file:///c:/Users/User/OneDrive/Desktop/Fund/Procfile), [runtime.txt](file:///c:/Users/User/OneDrive/Desktop/Fund/runtime.txt)) running `gunicorn src.server:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120` with `/api/health` health check.
- Ensure `data/processed/funds_cleaned.csv`, `data/processed/fund_chunks.jsonl`, `data/sources_and_credits.txt`, `data/validation_report.json`, and `UI/index.html` are committed for deployment.
- Ensure startup logic initializes/restores `data/chroma/` from `data/processed/fund_chunks.jsonl` if missing on ephemeral disk during cold start (`EC-49`).
- Configure `GROQ_API_KEY` via Render environment variables (never in Git).
- Verify live Flask server HTTP endpoints (`/`, `/api/health`, `/api/funds`, `/api/compare`, `/api/scheduler/status`) locally under single-worker memory discipline (`< 512 MB` RAM).

### Goal
Deploy FundCompare as a stable, publicly accessible web application on Render's free tier within the `512 MB` RAM limit.

### Exit Criteria
- Render configuration (`render.yaml`, `Procfile`, `runtime.txt`) and Flask app (`src.server:app`) pass cold-start, health check, and live HTTP E2E checks cleanly under `512 MB` RAM.
