# FundCompare — System Architecture

This document defines the technical architecture for **FundCompare**, derived from [problemStatement.md](file:///c:/Users/User/OneDrive/Desktop/Fund/docs/problemStatement.md). The system is strictly divided into two decoupled pipelines:

1. **Offline Ingestion Pipeline** — Fetches, validates, cleans, chunks, embeds, and indexes the predefined Groww mutual fund dataset (and refreshes it on a schedule).
2. **Online Retrieval & Comparison Pipeline** — Accepts user queries/selections in Streamlit, enforces pre- and post-retrieval guardrails, performs hybrid vector + structured CSV lookup, and generates factual comparison summaries via Groq.

---

## 1. High-Level Split Architecture

```mermaid
flowchart LR
    subgraph OFFLINE["Offline Ingestion & Refresh (Phases 1-3, 9)"]
        direction TB
        SRC["Predefined Groww URLs<br/>(5 Slots -> 4 Unique + 1 Pending)"]
        ING["Phase 1: Fetch, Deduplicate<br/>& Standardize Data"]
        CHK["Phase 2: 1-Doc-per-Fund<br/>Structured Chunking"]
        EMB_OFF["Phase 3: FastEmbed ONNX<br/>(BAAI/bge-small-en-v1.5)"]
        SCHED["Phase 9: GitHub Actions<br/>Weekly Refresh Scheduler"]

        SRC --> ING
        SCHED -->|"Weekly / Manual Trigger"| ING
        ING --> CHK
        CHK --> EMB_OFF
    end

    subgraph STORAGE["Local Persistent Data Layer (data/)"]
        direction TB
        RAW[("data/raw/*.html<br/>Archived Groww Snapshots")]
        CSV[("data/processed/funds_cleaned.csv<br/>42-Column Verified Truth Store")]
        META[("data/sources_and_credits.txt<br/>& validation_report.json")]
        JSONL[("data/processed/fund_chunks.jsonl<br/>9-Section Fund Documents")]
        CHROMA[("data/chroma/<br/>ChromaDB Collection: mutual_funds")]
    end

    subgraph ONLINE["Online Retrieval & UI (Phases 4-8, 11)"]
        direction TB
        UI["Phases 7-8: Streamlit UI<br/>(Google Stitch Design)"]
        PRE["Phase 6: Pre-Retrieval<br/>Python Guardrails"]
        RET["Phase 4: Hybrid Retriever<br/>(FastEmbed + ChromaDB + CSV)"]
        GEN["Phase 5: Groq LLM<br/>(openai/gpt-oss-20b, temp 0.2)"]
        POST["Phase 6: Post-Retrieval<br/>Verification & Disclaimer"]

        UI --> PRE
        PRE --> RET
        RET --> GEN
        GEN --> POST
        POST --> UI
    end

    ING --> RAW
    ING --> CSV
    ING --> META
    CHK --> JSONL
    EMB_OFF --> CHROMA
    CHROMA -->|"Filtered Doc Retrieval"| RET
    CSV -->|"Exact Financial Figures"| RET
    CSV -->|"Ground Truth Check"| POST
```

---

## 2. Offline Ingestion Pipeline

The offline pipeline ensures that only verified, deduplicated, and standardized data from the predefined Groww URLs enters the application's storage layer. **No LLM calls occur during offline ingestion.**

### Offline Ingestion & Refresh Workflow

```mermaid
flowchart TD
    START(["Start Ingestion /<br/>GitHub Actions Cron"]) --> URLS["Load Predefined Groww URLs<br/>(Slots 1-5)"]
    URLS --> DEDUP{"Check URL & Scheme<br/>Uniqueness"}

    DEDUP -->|"Slot 5 duplicates Slot 4"| FLAG["Mark Slot 5 Pending<br/>& Exclude from CSV"]
    DEDUP -->|"4 Unique URLs"| FETCH["Fetch Groww HTML Pages<br/>(Permitted Access Only)"]

    FETCH --> CHECK_OK{"Fetch & Parse<br/>Succeeded?"}
    CHECK_OK -->|"No"| ROLLBACK["Retain Previous Valid Dataset<br/>Log Failed URL & Timestamp"]
    ROLLBACK --> DONE_ERR(["End: Preserve Last Verified State"])

    CHECK_OK -->|"Yes"| ARCHIVE["Archive Raw HTML<br/>in data/raw/"]
    ARCHIVE --> CLEAN["Extract mfServerSideData<br/>Standardize INR, %, ISO Dates<br/>Blocked/Missing -> 'Not Available'"]
    CLEAN --> DIFF{"Compare With<br/>Existing Dataset"}

    DIFF -->|"No Data Changes"| LOG_NOOP["Update last_attempted_refresh<br/>Skip Re-embedding"]
    LOG_NOOP --> DONE_OK(["End: Dataset Up to Date"])

    DIFF -->|"Changes Detected / Initial Run"| EXPORT["Write funds_cleaned.csv,<br/>sources_and_credits.txt<br/>& validation_report.json"]
    EXPORT --> CHUNK["Build 1 Document per Fund<br/>(9 Labeled Sections + Metadata)<br/>-> data/processed/fund_chunks.jsonl"]
    CHUNK --> EMBED["Compute Embeddings via FastEmbed<br/>BAAI/bge-small-en-v1.5 (ONNX)<br/>(No PyTorch / sentence-transformers)"]
    EMBED --> UPSERT["Upsert to Persistent ChromaDB<br/>Collection: mutual_funds<br/>Metric: Cosine | ID: fund_id"]
    UPSERT --> LOG_OK["Record last_successful_refresh<br/>& Detected Changes"]
    LOG_OK --> DONE_OK
```

### Offline Component Responsibilities

| Stage | Module / Output | Key Rules & Implementation Details |
| --- | --- | --- |
| **1. URL Validation & Fetch** | `data/raw/*.html` | Fetches only the predefined Groww URLs. Slot 5 currently duplicates Slot 4 (`hdfc-short-term-fund-direct-plan-growth`), so only 4 unique funds are loaded and Slot 5 is flagged pending. |
| **2. Extraction & Cleaning** | `data/processed/funds_cleaned.csv`<br/>`data/validation_report.json`<br/>`data/sources_and_credits.txt` | Parses Groww's `mfServerSideData`. Standardizes dates (`YYYY-MM-DD`), currency (`INR` / `INR Crores`), and percentages (`2 d.p.`). Uses `return_stats[0].risk` for current Riskometer and `fund_manager_details` for active managers. Stores `"Not Available"` for missing/blocked values (never `0`, e.g., HDFC Defence Fund blocked lump sum). |
| **3. Structured Chunking** | `data/processed/fund_chunks.jsonl` | Produces **1 structured document per unique fund** containing 9 labeled sections (Fund Overview, NAV & AUM, Returns, Expense Ratio & Charges, Risk Information, Minimum Investment, Top Holdings, Fund Manager & Benchmark, Source & As-of Dates) plus metadata (`fund_id`, `fund_name`, `category`, `source_url`, `last_updated`, `data_date`). |
| **4. Vector Indexing** | `data/chroma/` (`mutual_funds`) | Embeds documents using **FastEmbed (`BAAI/bge-small-en-v1.5` ONNX)** to fit Render's `512 MB` RAM constraint. Uses `fund_id` as the unique ChromaDB document ID with upsert semantics so refreshes never create duplicate vectors. |
| **5. Scheduled Refresh** | GitHub Actions (Weekly Cron) | Re-runs ingestion weekly (and on manual trigger), diffs against prior snapshots, skips unnecessary re-embedding when unchanged, and preserves the last valid dataset on failure. |

---

## 3. Online Retrieval & Comparison Pipeline

The online pipeline handles live user interactions in Streamlit. It separates **semantic/entity matching** (`FastEmbed` + `ChromaDB`) from **numerical truth lookup** (`funds_cleaned.csv`) so the LLM never invents or misquotes financial figures.

### Online Query, Guardrails & Generation Flow

```mermaid
flowchart TD
    START(["User Enters Query or<br/>Selects 2-3 Funds in Streamlit"]) --> G1{"Pre-Retrieval Guardrails<br/>(Plain Python Rules)"}

    G1 -->|"Empty Query / Invalid Input"| ERR1["Show Clear Input Prompt<br/>or Error Message"]
    G1 -->|"Prompt Injection /<br/>External Website Request"| ERR2["Block Request Safely<br/>Enforce Fixed-Dataset Policy"]
    G1 -->|"Buy / Better / Future<br/>Prediction Request"| ERR3["Refuse Recommendation<br/>Offer Factual Comparison Only"]
    G1 -->|"Unloaded Fund or<br/>Count Not in 2..3"| ERR4["Reject Invalid Selection<br/>Show Loaded Fund List & Slot 5 Status"]

    G1 -->|"Valid: 2 or 3 Loaded Funds"| MATCH["Resolve Matched fund_ids<br/>(Names & Aliases e.g. HDFC Equity -> Flexi Cap)"]
    MATCH --> QEMB["Embed Query via FastEmbed<br/>BAAI/bge-small-en-v1.5 (ONNX)"]
    QEMB --> VDB["Query ChromaDB (mutual_funds)<br/>Metadata Filter: fund_id IN matched_ids"]
    VDB --> CSV_LOOKUP["Fetch Exact Verified Records<br/>from funds_cleaned.csv"]

    CSV_LOOKUP --> DEDUP_R["Deduplicate & Assemble<br/>Verified Comparison Payload"]
    DEDUP_R --> GROQ["Call Groq API (openai/gpt-oss-20b)<br/>Temp: 0.2 | Max Tokens: 500<br/>Generate Factual Differences Summary"]

    GROQ --> API_OK{"Groq API<br/>Succeeded?"}
    API_OK -->|"Timeout / Rate Limit"| FALLBACK["Show Verified Table & Charts<br/>+ Graceful Summary Fallback Notice"]
    API_OK -->|"Yes"| G2{"Post-Retrieval Guardrails<br/>(Python Rules + System Prompt)"}

    G2 -->|"Verify Numbers, URLs, Dates,<br/>'Not Available', Strip Advice"| RENDER["Render Streamlit Dashboard:<br/>1. Side-by-Side Comparison Table<br/>2. Visual Return & Cost Charts<br/>3. Factual Summary + Sources + Disclaimer"]
    FALLBACK --> RENDER
```

### Online Component Interaction Sequence

```mermaid
sequenceDiagram
    actor U as "User"
    participant UI as "Streamlit UI<br/>(Google Stitch)"
    participant PRE as "Pre-Retrieval<br/>Guardrails"
    participant RET as "Hybrid Retriever<br/>(FastEmbed + ChromaDB + CSV)"
    participant LLM as "Groq API<br/>(openai/gpt-oss-20b)"
    participant POST as "Post-Retrieval<br/>Validator"

    U->>UI: Select 2-3 funds or enter comparison query
    UI->>PRE: Validate query, intent, and fund names/aliases
    alt Invalid query, unloaded fund, >3 funds, injection, or advice request
        PRE-->>UI: Return policy-compliant error message
        UI-->>U: Display clear error & valid fund options
    else Valid 2-3 fund comparison
        PRE->>RET: Pass normalized query + matched fund_ids
        RET->>RET: Embed query with FastEmbed (ONNX)<br/>Query ChromaDB with fund_id filter
        RET->>RET: Load exact financial figures & dates<br/>from funds_cleaned.csv
        RET->>LLM: Send retrieved context + strict factual prompt<br/>(temp=0.2, max_tokens=500)
        LLM-->>POST: Return concise differences summary
        POST->>POST: Verify values vs CSV, enforce 'Not Available',<br/>attach source URLs, as-of dates & disclaimer
        POST-->>UI: Verified table payload, chart data, and summary
        UI-->>U: Render side-by-side table, charts, summary & footer
    end
```

### Online Component Responsibilities

| Layer | Technology / Policy | Responsibility |
| --- | --- | --- |
| **Presentation (UI/UX)** | **Google Stitch** + **Streamlit** | Displays welcome header, 5 fund slots (Slot 5 flagged pending/unavailable), natural language query box, Compare/Clear buttons, side-by-side table, comparison charts, factual summary, Groww source links, as-of dates, disclaimer, and last refresh timestamp. |
| **Pre-Retrieval Guardrails** | Pure Python rules | Blocks empty queries, prompt injections, external URL requests, recommendation/prediction prompts, unloaded funds, and comparisons outside `2–3` funds. Maps aliases (e.g., *HDFC Equity Fund* -> `hdfc-equity-fund-direct-growth`). |
| **Hybrid Retrieval** | **FastEmbed (ONNX)** + **ChromaDB** + **CSV** | Uses ChromaDB (`mutual_funds`) with `fund_id` metadata filtering for semantic context retrieval, while pulling all displayed numbers directly from `data/processed/funds_cleaned.csv` to eliminate numeric hallucination. |
| **Summary Generation** | **Groq** (`openai/gpt-oss-20b`) | Generates a concise (`<= 500` tokens, `temperature = 0.2`) factual summary of differences and similarities (expense ratio, returns, risk, minimum SIP, exit load, top holdings). Falls back gracefully on API/rate-limit errors while still displaying the verified table and charts. |
| **Post-Retrieval Validation** | Pure Python rules | Cross-checks numbers, source URLs, and as-of dates against `funds_cleaned.csv`; enforces `"Not Available"` for missing fields; strips any advisory language; attaches disclaimer and data-freshness status. |

---

## 4. Runtime & Deployment Architecture (Render Free Tier)

- **Hosting Target:** Render free web service (`512 MB` RAM limit) running Python `3.11` and Streamlit.
- **Memory Discipline:** Excluding PyTorch and `sentence-transformers` in favor of **FastEmbed (ONNX)** + local **ChromaDB** + **Groq API** keeps startup and inference memory comfortably under `512 MB`.
- **Secrets Management:** `GROQ_API_KEY` is loaded from `.env` locally (excluded via `.gitignore`) and injected via Render environment variables in production.
- **Cold Start & Recovery:** On startup, the app verifies `data/processed/funds_cleaned.csv` and initializes/restores `data/chroma/` from `data/processed/fund_chunks.jsonl` if the vector index is not yet present on disk.
