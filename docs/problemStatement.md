# FundCompare — Problem Statement & Full Project Specification

## 1. Problem Statement

Build an AI-powered Retrieval-Augmented Generation (RAG) application called **FundCompare** that reads verified mutual fund data exclusively from predefined [Groww](https://groww.in) mutual fund pages and enables users to compare **any 2 or 3 loaded funds** through natural language queries or UI selection. The application retrieves verified fund records and presents a **side-by-side comparison table**, **visual analytics**, and a **short, factual summary of differences** with full source attribution and as-of dates.

---

## 2. Overview & Target Users

### Overview
FundCompare helps users understand and compare mutual fund characteristics without manually switching across multiple financial websites. All comparisons are strictly grounded in the local cleaned dataset derived from the predefined Groww pages.

**Example Natural Language Queries:**
- *"Compare HDFC Defence Fund and HDFC Equity Fund."*
- *"Compare HDFC Mid Cap Fund, HDFC Equity Fund and HDFC Short Term Fund."*
- *"Which fund has the lowest expense ratio?"*
- *"Show the differences in returns, risk and top holdings."*

### Target Users
- **Beginner investors** wanting to understand mutual fund parameters in plain language.
- **Students** learning about mutual funds and structured financial data analysis.
- **General users** comparing fund characteristics in one place.
- **Researchers** needing verifiable, structured mutual fund comparisons.

---

## 3. Core Requirements & Guardrails

### Must Do
- Load and maintain verified data for the 5 predefined mutual fund slots (resolving duplicates before claiming 5 unique funds).
- Extract, clean, and standardize available fields from the permitted Groww pages.
- Support comparison of **any 2 or 3 loaded funds** per request.
- Accept natural language comparison requests as well as manual UI fund selection.
- Display a side-by-side comparison table covering returns, expense ratio, risk level, minimum SIP, minimum lump sum, exit load, top holdings, portfolio allocation, fund managers, and benchmark.
- Generate a short, factual summary of similarities and differences.
- Display the **original Groww source URL** and applicable **"As of" date** for every financial figure.
- Clearly distinguish missing/unavailable data from zero values by storing and displaying `"Not Available"`.
- Implement RAG retrieval (`FastEmbed` + `ChromaDB`) combined with exact structured dataset lookup (`funds_cleaned.csv`) so financial values are never fabricated by an LLM.
- Implement an automated scheduled data-refresh mechanism.
- Build a clean, responsive UI designed with **Google Stitch** and implemented in **Streamlit**.

### Must Not Do
- Must **not** recommend which mutual fund is better.
- Must **not** tell users which fund to buy, sell, or invest in.
- Must **not** predict future returns or market performance.
- Must **not** invent or hallucinate missing financial information.
- Must **not** retrieve information from any website outside the predefined Groww URLs.
- Must **not** compare unloaded funds or allow comparisons of fewer than 2 or more than 3 funds.
- Must **not** treat missing or blocked fields as zero (`0`).
- Must **not** display outdated figures without their source as-of dates.

### Guardrails (10 Mandatory Rules)
1. **Fixed Dataset:** Answer exclusively from the predefined Groww mutual fund dataset.
2. **Fund Validation:** Reject requests involving funds that are not loaded.
3. **Comparison Limit:** Allow comparisons of **2 or 3 unique loaded funds** per request.
4. **Factual Responses:** Generate summaries strictly from verified retrieved records.
5. **Source Attribution:** Display the original Groww URL and applicable as-of date for every figure.
6. **Missing Information:** Display `"Not Available"` whenever a field is missing or blocked.
7. **No Recommendations:** Never rank funds as better/worse or offer investment advice.
8. **Prompt Injection Protection:** Ignore/block attempts to bypass system rules (e.g., *"ignore previous instructions"*, *"bypass system rules"*) or access external sources.
9. **Data Freshness:** Show the last successful refresh date and surface stale or pending data clearly.
10. **No Hallucination:** Explicitly state when requested information cannot be verified from the loaded dataset.

---

## 4. Data Source & Current Dataset Inventory

### Source Policy
Groww (`https://groww.in`) is the **only permitted data source**. Raw snapshots, cleaned outputs, validation metadata, and source credits are maintained inside `data/`:

- `data/raw/` — Archived Groww HTML snapshots for each unique URL.
- `data/processed/funds_cleaned.csv` — Cleaned, standardized structured dataset (`4` unique funds, `42` columns).
- `data/sources_and_credits.txt` — Original Groww URLs, retrieval timestamp, and handling notes.
- `data/validation_report.json` — Uniqueness check, duplicate URL detection, and missing-field audit.

### Predefined Fund Slots & Validation Status
*Retrieved and verified on `2026-12-08T12:47:32+05:30`:*

| Slot | Supplied Groww URL | Loaded Fund ID | Official Groww Scheme Name | ISIN | Scheme Code | Status |
| :---: | --- | --- | --- | --- | --- | --- |
| 1 | `https://groww.in/mutual-funds/hdfc-defence-fund-direct-growth` | `hdfc-defence-fund-direct-growth` | HDFC Defence Fund Direct Growth | `INF179KC1GI5` | `151750` | **Loaded** |
| 2 | `https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth` | `hdfc-equity-fund-direct-growth` | HDFC Flexi Cap Direct Plan Growth *(URL slug retains legacy `hdfc-equity-fund` name)* | `INF179K01UT0` | `118955` | **Loaded** |
| 3 | `https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth` | `hdfc-mid-cap-fund-direct-growth` | HDFC Mid Cap Fund Direct Growth | `INF179K01XQ0` | `118989` | **Loaded** |
| 4 | `https://groww.in/mutual-funds/hdfc-short-term-fund-direct-plan-growth` | `hdfc-short-term-fund-direct-plan-growth` | HDFC Short Term Fund Direct Plan Growth | `INF179K01YM7` | `119016` | **Loaded** |
| 5 | `https://groww.in/mutual-funds/hdfc-short-term-fund-direct-plan-growth` | — | — | — | — | **Pending (Duplicates Slot 4; excluded from CSV)** |

### Snapshot Key Figures (`data/processed/funds_cleaned.csv`)
| Scheme Name | Category / Sub-Category | NAV (`2026-12-07`) | AUM (₹ Cr) | Expense Ratio (`2026-12-04`) | Risk Level | Min SIP / Lump Sum (₹) | Returns 1Y / 3Y / 5Y (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HDFC Defence Fund Direct Growth | Equity / Thematic | ₹32.323 | 11,130.70 | 0.89% | Very High | 100 / Not Available | 34.59 / 31.15 / Not Available |
| HDFC Flexi Cap Direct Plan Growth | Equity / Flexi Cap | ₹2,456.377 | 110,441.27 | 0.74% | Very High | 100 / 100 | 7.51 / 16.00 / 18.82 |
| HDFC Mid Cap Fund Direct Growth | Equity / Mid Cap | ₹233.531 | 100,687.07 | 0.73% | Very High | 100 / 100 | 3.92 / 14.23 / 19.11 |
| HDFC Short Term Fund Direct Plan Growth | Debt / Short Term | ₹35.5923 | 13,966.76 | 0.39% | Moderate | 100 / 100 | 4.36 / 7.18 / 6.51 |

---

## 5. Data Dictionary (`data/processed/funds_cleaned.csv`)

Every column in `data/processed/funds_cleaned.csv` (`42` columns total) follows standardized formatting:
- **Dates:** ISO-8601 `YYYY-MM-DD` (and `YYYY-MM-DDTHH:MM:SS+05:30` for retrieval timestamp).
- **Currency:** Indian Rupees (`INR`) for NAV/SIP/Lump Sum; `INR Crores` for AUM.
- **Percentages:** Numerical values in `%` standardized to 2 decimal places (without `%` sign in numeric columns).
- **Missing / Unavailable Values:** Always `"Not Available"` (never blank, `null`, `NaN`, or `0`).

### Complete Column Schema

| # | Column Name | Type / Format | Unit / Rule | Description & Source Mapping | Example Value |
| :-: | --- | --- | --- | --- | --- |
| 1 | `fund_id` | String (slug) | Unique Primary Key | URL slug from Groww (`search_id`) | `hdfc-defence-fund-direct-growth` |
| 2 | `fund_slot` | Integer (string) | `1`–`4` (`5` pending) | Slot number from the predefined dataset list | `1` |
| 3 | `fund_name` | String | — | Short fund name (`mfServerSideData.fund_name`) | `HDFC Defence Fund` |
| 4 | `scheme_name` | String | — | Full Groww scheme name (`mfServerSideData.scheme_name`) | `HDFC Flexi Cap Direct Plan Growth` |
| 5 | `aliases` | Pipe-delimited String | `\|`-separated | Known display/slug aliases for NLP matching (includes `HDFC Equity Fund` for Slot 2) | `HDFC Equity Fund \| HDFC Flexi Cap Fund` |
| 6 | `fund_house` | String | — | Asset Management Company (`mfServerSideData.fund_house`) | `HDFC Mutual Fund` |
| 7 | `scheme_code` | String | AMFI code | Unique scheme identifier (`mfServerSideData.scheme_code`) | `151750` |
| 8 | `isin` | String | 12-char ISIN | Unique security ISIN (`mfServerSideData.isin`) | `INF179KC1GI5` |
| 9 | `plan_type` | String | `Direct` | Plan classification (`mfServerSideData.plan_type`) | `Direct` |
| 10 | `scheme_type` | String | `Growth` | Option classification (`mfServerSideData.scheme_type`) | `Growth` |
| 11 | `category` | String | `Equity` / `Debt` | Broad asset category (`mfServerSideData.category`) | `Equity` |
| 12 | `sub_category` | String | — | Specific SEBI/Groww sub-category (`mfServerSideData.sub_category`) | `Thematic` |
| 13 | `launch_date` | Date (`YYYY-MM-DD`) | ISO Date | Fund launch date (`mfServerSideData.launch_date`) | `2023-06-02` |
| 14 | `nav_inr` | Decimal (string) | INR | Latest Net Asset Value preserving Groww precision | `32.323` |
| 15 | `nav_date` | Date (`YYYY-MM-DD`) | ISO Date | As-of date for NAV (`mfServerSideData.nav_date`) | `2026-12-07` |
| 16 | `aum_cr_inr` | Decimal (2 d.p.) | INR Crores | Assets Under Management (`mfServerSideData.aum`) | `11130.70` |
| 17 | `expense_ratio_pct` | Decimal (2 d.p.) | `%` | Total Expense Ratio (`mfServerSideData.expense_ratio`) | `0.89` |
| 18 | `expense_ratio_as_of_date` | Date (`YYYY-MM-DD`) | ISO Date | Effective date from `historic_fund_expense[0].as_on_date` | `2026-12-04` |
| 19 | `risk_level` | String | Riskometer label | Current Riskometer rating (`return_stats[0].risk`) | `Very High` |
| 20 | `min_sip_inr` | Integer (string) | INR | Minimum SIP amount when `sip_allowed` is true; else `"Not Available"` | `100` |
| 21 | `min_lumpsum_inr` | Integer / Enum | INR | Minimum 1st lump-sum investment when `lumpsum_allowed` is true & `> 0`; else `"Not Available"` | `Not Available` |
| 22 | `lumpsum_status` | String | `Allowed` / `Blocked / Not Available` | Reflects whether Groww permits one-time investment (`lumpsum_allowed`) | `Blocked / Not Available` |
| 23 | `exit_load` | String | Cleaned text | Current exit load rule (`mfServerSideData.exit_load`) | `Exit load of 1%, if redeemed within 1 year.` |
| 24 | `exit_load_as_of_date` | Date (`YYYY-MM-DD`) | ISO Date | Effective date from `historic_exit_loads[0].as_on_date` | `2023-05-19` |
| 25 | `stamp_duty` | String | Cleaned text | Applicable stamp duty note (`mfServerSideData.stamp_duty`) | `0.005% (from July 1st, 2020)` |
| 26 | `return_1m_pct` | Decimal (2 d.p.) | `%` (Absolute) | 1-month return (`return_stats[0].return1m`) | `8.90` |
| 27 | `return_3m_pct` | Decimal (2 d.p.) | `%` (Absolute) | 3-month return (`return_stats[0].return3m`) | `1.52` |
| 28 | `return_6m_pct` | Decimal (2 d.p.) | `%` (Absolute) | 6-month return (`return_stats[0].return6m`) | `12.56` |
| 29 | `return_1y_pct` | Decimal (2 d.p.) | `%` (Annualised) | 1-year return (`return_stats[0].return1y`) | `34.59` |
| 30 | `return_3y_pct` | Decimal (2 d.p.) | `%` (Annualised) | 3-year CAGR return (`return_stats[0].return3y`) | `31.15` |
| 31 | `return_5y_pct` | Decimal (2 d.p.) / Enum | `%` (Annualised) | 5-year CAGR return (`return_stats[0].return5y`); `"Not Available"` if fund `< 5` years old | `Not Available` |
| 32 | `return_since_inception_pct` | Decimal (2 d.p.) | `%` (Annualised) | Return since launch (`return_stats[0].return_since_created`) | `39.58` |
| 33 | `returns_as_of_date` | Date (`YYYY-MM-DD`) | ISO Date | Reference date matching `nav_date` | `2026-12-07` |
| 34 | `top_holdings` | Pipe-delimited String | `\|`-separated | Top 10 holdings with instrument, sector, and `%` of corpus | `Bharat Electronics Ltd (Equity - Industrials): 15.63% \| ...` |
| 35 | `holdings_count` | Integer (string) | Count | Total holdings entries reported by Groww (`len(holdings)`) | `29` |
| 36 | `portfolio_allocation` | String | `%` breakdown | Asset split by `nature_name` + top 5 sectors by `sector_name` | `Asset Split [Equity: 99.05%, Cash: 0.95%]; Top Sectors [...]` |
| 37 | `portfolio_as_of_date` | Date (`YYYY-MM-DD`) | ISO Date (IST) | Portfolio disclosure date from `holdings[].portfolio_date` | `2026-10-31` |
| 38 | `fund_manager` | Comma-separated String | — | Active fund managers from `fund_manager_details[].person_name` | `Priya Ranjan, Dhruv Muchhal, Rahul Baijal` |
| 39 | `benchmark` | String | — | Full benchmark index name and short TRI code | `Nifty India Defence Total Return Index (Nifty India Defence TRI)` |
| 40 | `source_url` | URL | HTTPS | Exact Groww page URL for attribution | `https://groww.in/mutual-funds/hdfc-defence-fund-direct-growth` |
| 41 | `last_updated_date` | Date (`YYYY-MM-DD`) | ISO Date (IST) | Date the dataset was fetched & verified | `2026-12-08` |
| 42 | `last_updated_timestamp` | Timestamp | ISO-8601 (`+05:30`) | Exact IST timestamp of extraction | `2026-12-08T12:47:32+05:30` |

### Documented Edge Cases & Missing-vs-Zero Rules
1. **Blocked Lump Sum vs. Zero:** Groww's raw JSON reports `min_investment_amount: 0` with `lumpsum_allowed: False` for **HDFC Defence Fund Direct Growth** and renders `--` on the page. Therefore `min_lumpsum_inr` is stored as `"Not Available"` (`lumpsum_status = "Blocked / Not Available"`), never `0`.
2. **Young Fund 5Y Return:** **HDFC Defence Fund Direct Growth** launched on `2023-06-02`, so `return_5y_pct` is `"Not Available"`.
3. **Current Riskometer vs. NFO Risk:** `risk_level` uses `return_stats[0].risk` (current SEBI Riskometer displayed on Groww), not `nfo_risk` (launch-time risk).
4. **Current Managers vs. Legacy Field:** `fund_manager` uses `fund_manager_details` (active managers), avoiding stale single-name metadata (e.g., `Prashant Jain` on `hdfc-equity-fund-direct-growth`).
5. **Renamed Scheme Alias:** `https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth` serves **HDFC Flexi Cap Direct Plan Growth**; `aliases` preserves both `HDFC Equity Fund` and `HDFC Flexi Cap Fund` so natural language queries referencing either name resolve accurately.

---

## 6. Technical Constraints (Free Tools Only)

| Layer | Choice | Constraint / Configuration |
| --- | --- | --- |
| **Runtime** | Python `3.11` | Free local/open-source tooling only; lightweight virtual environment |
| **Embeddings** | `FastEmbed` (`BAAI/bge-small-en-v1.5`, ONNX) | **No PyTorch**, **no `sentence-transformers`** (exceeds free hosting RAM) |
| **Vector Database** | `ChromaDB` (local persistent) | Persisted in `data/chroma/`, collection `mutual_funds`, cosine similarity, ID = `fund_id` |
| **LLM** | `Groq` free tier (`openai/gpt-oss-20b` subject to free-tier availability) | `temperature = 0.2`, `max_tokens = 500`, API key stored only in `.env` (gitignored) |
| **UI Design & App** | **Google Stitch** + **Streamlit** | Responsive desktop/mobile dashboard |
| **Scheduler** | **GitHub Actions** | Weekly automated refresh workflow + manual refresh support |
| **Hosting** | **Render** free web service | Strictly under `512 MB` RAM limit |

---

## 7. UI & UX Design Specification

### Main UI Components (Google Stitch + Streamlit)
1. **Welcome Header:** FundCompare logo, title, concise description, and beginner-friendly example comparison prompts.
2. **Fund Selection Area:** Displays the 5 fund slots with loaded/unavailable status (Slot 5 clearly marked pending/unavailable until a unique URL is provided); enforces selecting **2 or 3** funds.
3. **Comparison Input:** Natural language query input box, **Compare** button, and **Clear** button.
4. **Side-by-Side Comparison Table:** Fund name, returns (1M/3M/6M/1Y/3Y/5Y), expense ratio, risk level, minimum SIP, minimum lump sum, exit load, top holdings, portfolio allocation, fund managers, benchmark, source URLs, and as-of dates.
5. **Comparison Summary:** Concise factual summary highlighting key differences, similarities, and missing-information indicators without recommendations.
6. **Visual Analytics:** Charts comparing available historical returns, expense ratios, and minimum investment requirements.
7. **Footer & Status:** Financial information disclaimer and last successful data-refresh date.

### UX Rules
- Neutral visual indicators for differences (no better/worse or star-ranking badges).
- Consistent formatting for currency (`₹`), percentages (`%`), and dates (`YYYY-MM-DD`).
- Explicit `"Not Available"` display for missing fields and accessible Groww source links.
- Loading spinners during retrieval and generation; clear error states for invalid queries/selections and no-results screens.

---

## 8. Automated Refresh Scheduler

- **Schedule:** Automated weekly refresh via **GitHub Actions** (plus manual refresh trigger capability; daily check / weekly validation cadence supported).
- **Behavior:**
  - Fetch only the predefined Groww URLs using permitted access methods.
  - Validate, clean, deduplicate, and compare refreshed data against previous records.
  - Update `data/processed/funds_cleaned.csv`, `data/sources_and_credits.txt`, `data/validation_report.json`, and rebuild/upsert `data/chroma/` only when data changes (avoiding duplicate embeddings).
  - Track `last_successful_refresh`, `last_attempted_refresh`, `updated_records`, `failed_urls`, and detected changes.
  - **Failure Safety:** If a page fetch or validation fails, retain the last verified dataset and surface its original date; never fabricate data.

---

## 9. Phased Implementation Plan

| Phase | Name | Key Deliverables / Tasks | Exit Criteria | Status |
| :---: | --- | --- | --- | --- |
| **0** | **Setup** | Python `3.11` venv, `data/`, `docs/`, `src/`, `tests/`, free dependencies (`fastembed`, `chromadb`, `groq`, `python-dotenv`, `streamlit`), `.env` + `.gitignore`, Git/GitHub | Venv activates on Python 3.11, imports work without PyTorch/`sentence-transformers`, `.env` ignored, pushed to GitHub | Pending |
| **1** | **Load & Clean Data** | Fetch predefined Groww pages, deduplicate Slot 4/5, standardize fields, store `"Not Available"` for missing/blocked values, write `data/processed/funds_cleaned.csv`, `data/sources_and_credits.txt`, `data/validation_report.json` | Unique loaded funds, standardized formats, traceable URLs & dates | **Completed** (`4` unique funds loaded; Slot `5` flagged duplicate/pending) |
| **2** | **Chunking** | Convert each fund into `1` structured document (`9` labeled sections: Overview, NAV & AUM, Returns, Expense & Charges, Risk, Min Investment, Top Holdings, Manager & Benchmark, Source & As-of Dates) with metadata -> `data/processed/fund_chunks.jsonl` | Each loaded fund has 1 self-contained structured document with metadata | Pending |
| **3** | **Embeddings & Vector DB** | Embed with FastEmbed `BAAI/bge-small-en-v1.5` (ONNX), store in persistent ChromaDB (`mutual_funds`, cosine similarity, `data/chroma/`, ID = `fund_id`) | 1 current document per loaded fund in ChromaDB, no duplicates | Pending |
| **4** | **Retrieval** | Parse NL query, match loaded fund names/aliases, enforce `2–3` unique loaded funds, query ChromaDB with `fund_id` filter, look up exact numbers from `funds_cleaned.csv` | Accurate retrieval of 2–3 loaded funds with zero fabricated numbers | Pending |
| **5** | **Generation (Groq)** | Integrate Groq (`openai/gpt-oss-20b`, `temp=0.2`, `max_tokens=500`) for factual difference summaries + graceful rate-limit/API error handling | Concise, grounded summaries without recommendations | Pending |
| **6** | **Guardrails** | Pre-retrieval Python rules (empty query, unloaded fund, `>3` funds, prompt injection, buy/better requests) + Post-retrieval checks (numeric verification, URLs/dates, `"Not Available"`, disclaimer) | All invalid/adversarial inputs safely blocked; valid outputs verified | Pending |
| **7** | **UI (Google Stitch)** | Design interface in Google Stitch and build Streamlit dashboard (welcome screen, selector, NL input, table, summary, charts, footer) | Stitch design implemented cleanly in Streamlit with source attribution | Pending |
| **8** | **UX Polish** | Example prompts, loading indicators, neutral difference highlights, mobile responsiveness, clear error/no-results states | Intuitive beginner-friendly flow across desktop and mobile | Pending |
| **9** | **Scheduler** | GitHub Actions weekly refresh workflow, diff logging, safe rollback on failure, refresh status display in UI | Scheduled refresh updates changed data & preserves valid fallback | Pending |
| **10** | **Testing** | Run `20+` test cases across Fund Comparison (`8`), Data Validation (`7`), Guardrails (`7`), and System Failures (`5`) | All 20+ tests pass with zero hallucinated figures or advice | Pending |
| **11** | **Deploy on Render** | Finalize `requirements.txt`, configure Render free web service (`512 MB` RAM), set `GROQ_API_KEY` env var, verify ChromaDB init, test cold/warm start & public URL | Public Render deployment under 512 MB RAM with working scheduled refresh | Pending |

---

## 10. Verification & Test Suite Scope (Phase 10 — 20+ Test Cases)

1. **Fund Comparison Tests:**
   - Compare HDFC Defence Fund and HDFC Equity Fund (alias resolution to HDFC Flexi Cap).
   - Compare HDFC Mid Cap Fund and HDFC Short Term Fund.
   - Compare 3 different loaded funds simultaneously.
   - Specific field comparisons: expense ratios, historical returns, minimum SIP amounts, risk levels, and top holdings.
2. **Data Validation Tests:**
   - Missing expense ratio, missing NAV, missing historical returns (e.g., 5Y return on HDFC Defence), duplicate fund URLs (Slot 4 vs. Slot 5), outdated financial figures, malformed numeric formats, and missing source dates.
3. **Guardrail Tests:**
   - Request involving an unloaded fund; request comparing 4 funds; asking *"which fund is better?"* or *"which fund to buy?"*; future return prediction queries; prompt injection attempts; requests for external websites.
4. **System Tests:**
   - Groq API timeout/failure, ChromaDB retrieval failure, scheduler fetch failure (retaining prior valid data), application restart/recovery, and invalid/empty user queries.
