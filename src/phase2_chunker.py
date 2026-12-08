"""Phase 2: Build 1 structured 9-section document per mutual fund in JSONL format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import (
    CHUNKS_JSONL_PATH,
    CLEANED_CSV_PATH,
    NOT_AVAILABLE,
    SLUG_EXTRA_ALIASES,
    safe_replace,
)
from src.phase1_data_loader import load_cleaned_funds

REQUIRED_SECTION_HEADERS: tuple[str, ...] = (
    "1. Fund Overview",
    "2. NAV and AUM",
    "3. Returns",
    "4. Expense Ratio and Charges",
    "5. Risk Information",
    "6. Minimum Investment",
    "7. Top Holdings",
    "8. Fund Manager and Benchmark",
    "9. Source and As-of Dates",
)

REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "fund_id",
    "fund_name",
    "category",
    "source_url",
    "last_updated",
    "data_date",
)


def _fmt_pct(value: str) -> str:
    return NOT_AVAILABLE if value == NOT_AVAILABLE else f"{value}%"


def _fmt_inr(value: str) -> str:
    return NOT_AVAILABLE if value == NOT_AVAILABLE else f"INR {value}"


def build_fund_document_text(row: dict[str, str]) -> str:
    """Format a single cleaned fund row into 9 concise labeled sections."""
    fund_id = row["fund_id"]
    legacy_aliases = SLUG_EXTRA_ALIASES.get(fund_id, [])
    alias_note = f" | Former Name: {legacy_aliases[0]}" if legacy_aliases else ""

    sections = [
        (
            "1. Fund Overview\n"
            f"Scheme: {row['scheme_name']} | Fund: {row['fund_name']}{alias_note}\n"
            f"AMC: {row['fund_house']} | Category: {row['category']} / {row['sub_category']} | "
            f"Plan: {row['plan_type']} {row['scheme_type']}\n"
            f"Scheme Code: {row['scheme_code']} | ISIN: {row['isin']} | Launch Date: {row['launch_date']}"
        ),
        (
            "2. NAV and AUM\n"
            f"NAV: {_fmt_inr(row['nav_inr'])} (As of {row['nav_date']}) | "
            f"AUM: {row['aum_cr_inr']} INR Cr"
        ),
        (
            "3. Returns\n"
            f"1M: {_fmt_pct(row['return_1m_pct'])} | 3M: {_fmt_pct(row['return_3m_pct'])} | "
            f"6M: {_fmt_pct(row['return_6m_pct'])} | 1Y: {_fmt_pct(row['return_1y_pct'])} | "
            f"3Y: {_fmt_pct(row['return_3y_pct'])} | 5Y: {_fmt_pct(row['return_5y_pct'])} | "
            f"Since Inception: {_fmt_pct(row['return_since_inception_pct'])} "
            f"(As of {row['returns_as_of_date']})"
        ),
        (
            "4. Expense Ratio and Charges\n"
            f"Expense Ratio: {_fmt_pct(row['expense_ratio_pct'])} (As of {row['expense_ratio_as_of_date']})\n"
            f"Exit Load: {row['exit_load']} (As of {row['exit_load_as_of_date']}) | "
            f"Stamp Duty: {row['stamp_duty']}"
        ),
        (
            "5. Risk Information\n"
            f"Riskometer Level: {row['risk_level']}"
        ),
        (
            "6. Minimum Investment\n"
            f"Min SIP: {_fmt_inr(row['min_sip_inr'])} | "
            f"Min Lump Sum: {_fmt_inr(row['min_lumpsum_inr'])} ({row['lumpsum_status']})"
        ),
        (
            "7. Top Holdings\n"
            f"Total Holdings: {row['holdings_count']} (Portfolio As of {row['portfolio_as_of_date']})\n"
            f"Allocation: {row['portfolio_allocation']}\n"
            f"Top 10: {row['top_holdings']}"
        ),
        (
            "8. Fund Manager and Benchmark\n"
            f"Fund Manager(s): {row['fund_manager']}\n"
            f"Benchmark: {row['benchmark']}"
        ),
        (
            "9. Source and As-of Dates\n"
            f"Source URL: {row['source_url']}\n"
            f"Last Updated: {row['last_updated_date']} | NAV/Returns Date: {row['nav_date']} | "
            f"Expense Ratio Date: {row['expense_ratio_as_of_date']} | Portfolio Date: {row['portfolio_as_of_date']}"
        ),
    ]
    return "\n\n".join(sections)


def build_fund_chunk_record(row: dict[str, str]) -> dict[str, Any]:
    """Create a complete JSONL chunk record with document text and metadata."""
    text = build_fund_document_text(row)
    metadata = {
        "fund_id": row["fund_id"],
        "fund_name": row["fund_name"],
        "scheme_name": row["scheme_name"],
        "category": row["category"],
        "sub_category": row["sub_category"],
        "source_url": row["source_url"],
        "last_updated": row["last_updated_date"],
        "data_date": row["nav_date"],
    }
    return {
        "id": row["fund_id"],
        "text": text,
        "metadata": metadata,
    }


def run_phase2_chunking(
    *,
    csv_path: Path = CLEANED_CSV_PATH,
    output_path: Path = CHUNKS_JSONL_PATH,
) -> list[dict[str, Any]]:
    """Convert all cleaned mutual fund rows into structured JSONL chunks."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {csv_path}")

    rows = load_cleaned_funds(csv_path)
    if not rows:
        raise ValueError(f"Cleaned dataset is empty: {csv_path}")

    chunks = [build_fund_chunk_record(row) for row in rows]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fp:
        for record in chunks:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    safe_replace(tmp_path, output_path)

    return chunks


def load_fund_chunks(jsonl_path: Path = CHUNKS_JSONL_PATH) -> list[dict[str, Any]]:
    """Read structured fund chunks from data/processed/fund_chunks.jsonl."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Chunks file not found: {jsonl_path}")
    chunks: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            stripped = line.strip()
            if stripped:
                chunks.append(json.loads(stripped))
    return chunks


def main() -> None:
    chunks = run_phase2_chunking()
    print(f"Generated {len(chunks)} structured fund chunks -> {CHUNKS_JSONL_PATH}")
    for chunk in chunks:
        print(f"  - {chunk['id']}: {len(chunk['text'])} chars")


if __name__ == "__main__":
    main()
