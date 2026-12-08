"""Shared configuration constants, environment settings, and paths for FundCompare."""

import os
import shutil
import time
from datetime import timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

IST = timezone(timedelta(hours=5, minutes=30))


def safe_replace(src: Path, dst: Path, retries: int = 8, delay_sec: float = 0.15) -> None:
    """Replace dst with src atomically, retrying briefly on transient Windows/OneDrive file locks."""
    for attempt in range(retries):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                shutil.copyfile(src, dst)
                src.unlink(missing_ok=True)
                return
            time.sleep(delay_sec)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHROMA_DIR = DATA_DIR / "chroma"

CLEANED_CSV_PATH = PROCESSED_DATA_DIR / "funds_cleaned.csv"
CHUNKS_JSONL_PATH = PROCESSED_DATA_DIR / "fund_chunks.jsonl"
SOURCES_CREDITS_PATH = DATA_DIR / "sources_and_credits.txt"
VALIDATION_REPORT_PATH = DATA_DIR / "validation_report.json"
SCHEDULER_STATUS_PATH = DATA_DIR / "scheduler_status.json"

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "mutual_funds")

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "llama-3.1-8b-instant")
GROQ_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.2"))
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "500"))
GROQ_TIMEOUT_SECONDS = int(os.getenv("GROQ_TIMEOUT_SECONDS", "20"))
SESSION_TTL_MINUTES = int(os.getenv("SESSION_TTL_MINUTES", "30"))

NOT_AVAILABLE = "Not Available"

SUPPLIED_GROWW_SLOTS: list[tuple[int, str]] = [
    (1, "https://groww.in/mutual-funds/hdfc-defence-fund-direct-growth"),
    (2, "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth"),
    (3, "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"),
    (4, "https://groww.in/mutual-funds/hdfc-short-term-fund-direct-plan-growth"),
    (5, "https://groww.in/mutual-funds/hdfc-short-term-fund-direct-plan-growth"),
]

# Legacy scheme aliases for natural language resolution when a scheme is renamed on Groww.
SLUG_EXTRA_ALIASES: dict[str, list[str]] = {
    "hdfc-equity-fund-direct-growth": [
        "HDFC Equity Fund",
        "HDFC Equity Fund Direct Growth",
    ],
}

DATA_DICTIONARY_COLUMNS: list[str] = [
    "fund_id",
    "fund_slot",
    "fund_name",
    "scheme_name",
    "aliases",
    "fund_house",
    "scheme_code",
    "isin",
    "plan_type",
    "scheme_type",
    "category",
    "sub_category",
    "launch_date",
    "nav_inr",
    "nav_date",
    "aum_cr_inr",
    "expense_ratio_pct",
    "expense_ratio_as_of_date",
    "risk_level",
    "min_sip_inr",
    "min_lumpsum_inr",
    "lumpsum_status",
    "exit_load",
    "exit_load_as_of_date",
    "stamp_duty",
    "return_1m_pct",
    "return_3m_pct",
    "return_6m_pct",
    "return_1y_pct",
    "return_3y_pct",
    "return_5y_pct",
    "return_since_inception_pct",
    "returns_as_of_date",
    "top_holdings",
    "holdings_count",
    "portfolio_allocation",
    "portfolio_as_of_date",
    "fund_manager",
    "benchmark",
    "source_url",
    "last_updated_date",
    "last_updated_timestamp",
]
