"""Phase 1: Load, deduplicate, clean, and validate Groww mutual fund data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import (
    CLEANED_CSV_PATH,
    DATA_DICTIONARY_COLUMNS,
    IST,
    NOT_AVAILABLE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SLUG_EXTRA_ALIASES,
    SOURCES_CREDITS_PATH,
    SUPPLIED_GROWW_SLOTS,
    VALIDATION_REPORT_PATH,
    safe_replace,
)

_NEXT_DATA_RE = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)


def clean_str(value: Any) -> str:
    """Normalize whitespace and return 'Not Available' for blank or null values."""
    if value is None:
        return NOT_AVAILABLE
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    if not cleaned or cleaned in {"--", "N/A", "na", "null", "None", "nan", "NaN"}:
        return NOT_AVAILABLE
    return cleaned


def format_decimal(value: Any, decimals: int = 2) -> str:
    """Format numeric value with fixed decimal places, or return 'Not Available'."""
    if value is None or value == "":
        return NOT_AVAILABLE
    try:
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return NOT_AVAILABLE
        return f"{num:.{decimals}f}"
    except (TypeError, ValueError):
        return NOT_AVAILABLE


def format_nav(value: Any) -> str:
    """Preserve Groww NAV precision up to 4 decimals (minimum 2 decimals)."""
    if value is None or value == "":
        return NOT_AVAILABLE
    try:
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return NOT_AVAILABLE
        text = f"{num:.4f}".rstrip("0").rstrip(".")
        if "." not in text:
            return f"{text}.00"
        if len(text.split(".")[1]) == 1:
            return f"{text}0"
        return text
    except (TypeError, ValueError):
        return NOT_AVAILABLE


def parse_date_iso(value: Any, *, utc_to_ist: bool = False) -> str:
    """Standardize date strings into ISO-8601 YYYY-MM-DD format."""
    if not value:
        return NOT_AVAILABLE
    raw = str(value).strip()
    if not raw or raw in {"--", "null", "None"}:
        return NOT_AVAILABLE
    try:
        if utc_to_ist and raw.endswith("Z"):
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(IST)
            return dt.strftime("%Y-%m-%d")
        for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%fZ"):
            try:
                return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).strftime("%Y-%m-%d")
    except ValueError:
        return NOT_AVAILABLE


def deduplicate_slots(
    supplied_slots: list[tuple[int, str]],
) -> tuple[list[tuple[int, str]], list[dict[str, Any]]]:
    """Identify and exclude duplicate Groww URLs while preserving slot metadata."""
    seen: dict[str, int] = {}
    unique_slots: list[tuple[int, str]] = []
    duplicates: list[dict[str, Any]] = []

    for slot, url in supplied_slots:
        norm_url = url.strip().rstrip("/")
        if norm_url in seen:
            duplicates.append(
                {
                    "slot": slot,
                    "url": norm_url,
                    "duplicate_of_slot": seen[norm_url],
                    "status": "Excluded (Duplicate URL - Replacement Pending)",
                }
            )
            continue
        seen[norm_url] = slot
        unique_slots.append((slot, norm_url))

    return unique_slots, duplicates


def fetch_raw_html(url: str, dest_path: Path, timeout_sec: int = 20) -> None:
    """Fetch a permitted Groww page via curl.exe and write it atomically."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".html.tmp")
    curl_bin = "curl.exe" if sys.platform.startswith("win") else "curl"
    cmd = [
        curl_bin,
        "-fsSL",
        "--max-time",
        str(timeout_sec),
        "-A",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "-o",
        str(tmp_path),
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to fetch {url}: {result.stderr.strip()}")
    tmp_path.replace(dest_path)


def extract_mf_server_data(html_path: Path) -> dict[str, Any]:
    """Extract mfServerSideData dictionary from a Groww Next.js HTML snapshot."""
    if not html_path.is_file():
        raise FileNotFoundError(f"Missing raw Groww snapshot: {html_path}")
    html = html_path.read_text(encoding="utf-8")
    match = _NEXT_DATA_RE.search(html)
    if not match:
        raise ValueError(f"__NEXT_DATA__ script block not found in {html_path.name}")
    payload = json.loads(match.group(1))
    mf_data = payload.get("props", {}).get("pageProps", {}).get("mfServerSideData")
    if not isinstance(mf_data, dict) or not mf_data.get("scheme_name"):
        raise ValueError(f"Invalid or empty mfServerSideData in {html_path.name}")
    return mf_data


def _extract_holdings_and_allocation(
    holdings: list[dict[str, Any]],
) -> tuple[str, str, str, str]:
    """Build top-10 holdings string, count, asset/sector allocation, and portfolio date."""
    if not holdings:
        return NOT_AVAILABLE, NOT_AVAILABLE, NOT_AVAILABLE, NOT_AVAILABLE

    top_10: list[str] = []
    nature_totals: dict[str, float] = defaultdict(float)
    sector_totals: dict[str, float] = defaultdict(float)
    portfolio_dates: set[str] = set()

    for idx, item in enumerate(holdings):
        try:
            pct = float(item.get("corpus_per") or 0.0)
        except (TypeError, ValueError):
            pct = 0.0
        nature = clean_str(item.get("nature_name"))
        sector = clean_str(item.get("sector_name"))
        instrument = clean_str(item.get("instrument_name"))
        company = clean_str(item.get("company_name"))

        if nature != NOT_AVAILABLE:
            nature_totals[nature.title()] += pct
        if sector not in {NOT_AVAILABLE, "Unspecified"}:
            sector_totals[sector] += pct

        p_date = parse_date_iso(item.get("portfolio_date"), utc_to_ist=True)
        if p_date != NOT_AVAILABLE:
            portfolio_dates.add(p_date)

        if idx < 10:
            top_10.append(f"{company} ({instrument} - {sector}): {pct:.2f}%")

    alloc_parts = [
        f"{k}: {v:.2f}%"
        for k, v in sorted(nature_totals.items(), key=lambda x: -x[1])
    ]
    top_sectors = [
        f"{k}: {v:.2f}%"
        for k, v in sorted(sector_totals.items(), key=lambda x: -x[1])[:5]
    ]
    if alloc_parts:
        alloc_text = f"Asset Split [{', '.join(alloc_parts)}]"
        if top_sectors:
            alloc_text += f"; Top Sectors [{', '.join(top_sectors)}]"
    else:
        alloc_text = NOT_AVAILABLE

    portfolio_date = sorted(portfolio_dates)[-1] if portfolio_dates else NOT_AVAILABLE
    return " | ".join(top_10), str(len(holdings)), alloc_text, portfolio_date


def _build_aliases(slug: str, fund_name: str, scheme_name: str) -> str:
    """Build pipe-separated alias list for natural-language fund resolution."""
    slug_title = slug.replace("-", " ").title()
    candidates = [fund_name, scheme_name, slug_title, *SLUG_EXTRA_ALIASES.get(slug, [])]
    aliases: list[str] = []
    for candidate in candidates:
        if candidate != NOT_AVAILABLE and candidate not in aliases:
            aliases.append(candidate)
    return " | ".join(aliases) if aliases else NOT_AVAILABLE


def clean_fund_record(
    mf: dict[str, Any],
    *,
    slot: int,
    url: str,
    fetch_date: str,
    fetch_timestamp: str,
) -> dict[str, str]:
    """Transform a raw mfServerSideData record into a standardized Data Dictionary row."""
    slug = url.rstrip("/").split("/")[-1]
    return_stats = (mf.get("return_stats") or [{}])[0]

    # Prefer active manager list from fund_manager_details over legacy single-name field.
    active_managers = [
        clean_str(fm.get("person_name"))
        for fm in (mf.get("fund_manager_details") or [])
        if fm.get("person_name")
    ]
    fund_managers = (
        ", ".join(active_managers)
        if active_managers
        else clean_str(mf.get("fund_manager"))
    )

    # Distinguish blocked/disabled investment (0 in raw JSON) from actual Rs 0.
    sip_allowed = bool(mf.get("sip_allowed"))
    raw_sip = mf.get("min_sip_investment")
    min_sip = (
        format_decimal(raw_sip, 0)
        if sip_allowed and raw_sip is not None and float(raw_sip) > 0
        else NOT_AVAILABLE
    )

    lumpsum_allowed = bool(mf.get("lumpsum_allowed"))
    raw_lumpsum = mf.get("min_investment_amount")
    if lumpsum_allowed and raw_lumpsum is not None and float(raw_lumpsum) > 0:
        min_lumpsum = format_decimal(raw_lumpsum, 0)
        lumpsum_status = "Allowed"
    else:
        min_lumpsum = NOT_AVAILABLE
        lumpsum_status = "Blocked / Not Available" if not lumpsum_allowed else NOT_AVAILABLE

    top_holdings, holdings_count, portfolio_alloc, portfolio_as_of = (
        _extract_holdings_and_allocation(mf.get("holdings") or [])
    )

    hist_exp = (mf.get("historic_fund_expense") or [{}])[0]
    hist_exit = (mf.get("historic_exit_loads") or [{}])[0]

    fund_name = clean_str(mf.get("fund_name"))
    scheme_name = clean_str(mf.get("scheme_name"))
    nav_date_std = parse_date_iso(mf.get("nav_date"))

    benchmark_full = clean_str(mf.get("benchmark_name"))
    benchmark_short = clean_str(mf.get("benchmark"))
    if (
        benchmark_full != NOT_AVAILABLE
        and benchmark_short != NOT_AVAILABLE
        and benchmark_short != benchmark_full
    ):
        benchmark_val = f"{benchmark_full} ({benchmark_short})"
    else:
        benchmark_val = benchmark_full if benchmark_full != NOT_AVAILABLE else benchmark_short

    # Prefer current Riskometer (return_stats[0].risk) over NFO launch risk.
    risk_level = clean_str(return_stats.get("risk") or mf.get("nfo_risk"))

    row = {
        "fund_id": slug,
        "fund_slot": str(slot),
        "fund_name": fund_name,
        "scheme_name": scheme_name,
        "aliases": _build_aliases(slug, fund_name, scheme_name),
        "fund_house": clean_str(mf.get("fund_house")),
        "scheme_code": clean_str(mf.get("scheme_code")),
        "isin": clean_str(mf.get("isin")),
        "plan_type": clean_str(mf.get("plan_type")),
        "scheme_type": clean_str(mf.get("scheme_type")),
        "category": clean_str(mf.get("category")),
        "sub_category": clean_str(mf.get("sub_category")),
        "launch_date": parse_date_iso(mf.get("launch_date")),
        "nav_inr": format_nav(mf.get("nav")),
        "nav_date": nav_date_std,
        "aum_cr_inr": format_decimal(mf.get("aum"), 2),
        "expense_ratio_pct": format_decimal(mf.get("expense_ratio"), 2),
        "expense_ratio_as_of_date": parse_date_iso(hist_exp.get("as_on_date")),
        "risk_level": risk_level,
        "min_sip_inr": min_sip,
        "min_lumpsum_inr": min_lumpsum,
        "lumpsum_status": lumpsum_status,
        "exit_load": clean_str(mf.get("exit_load")),
        "exit_load_as_of_date": parse_date_iso(hist_exit.get("as_on_date")),
        "stamp_duty": clean_str(mf.get("stamp_duty")),
        "return_1m_pct": format_decimal(return_stats.get("return1m"), 2),
        "return_3m_pct": format_decimal(return_stats.get("return3m"), 2),
        "return_6m_pct": format_decimal(return_stats.get("return6m"), 2),
        "return_1y_pct": format_decimal(return_stats.get("return1y"), 2),
        "return_3y_pct": format_decimal(return_stats.get("return3y"), 2),
        "return_5y_pct": format_decimal(return_stats.get("return5y"), 2),
        "return_since_inception_pct": format_decimal(return_stats.get("return_since_created"), 2),
        "returns_as_of_date": nav_date_std,
        "top_holdings": top_holdings,
        "holdings_count": holdings_count,
        "portfolio_allocation": portfolio_alloc,
        "portfolio_as_of_date": portfolio_as_of,
        "fund_manager": fund_managers,
        "benchmark": benchmark_val,
        "source_url": url,
        "last_updated_date": fetch_date,
        "last_updated_timestamp": fetch_timestamp,
    }
    return row


def _deduplicate_by_identifiers(
    rows: list[dict[str, str]],
    duplicates: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Ensure uniqueness across scheme_code and ISIN even if URLs differ (EC-02)."""
    seen_codes: dict[str, int] = {}
    seen_isins: dict[str, int] = {}
    unique_rows: list[dict[str, str]] = []

    for row in rows:
        slot = int(row["fund_slot"])
        code = row["scheme_code"]
        isin = row["isin"]
        conflict_slot = None
        if code != NOT_AVAILABLE and code in seen_codes:
            conflict_slot = seen_codes[code]
        elif isin != NOT_AVAILABLE and isin in seen_isins:
            conflict_slot = seen_isins[isin]

        if conflict_slot is not None:
            duplicates.append(
                {
                    "slot": slot,
                    "url": row["source_url"],
                    "duplicate_of_slot": conflict_slot,
                    "status": "Excluded (Duplicate Scheme Code/ISIN)",
                }
            )
            continue

        if code != NOT_AVAILABLE:
            seen_codes[code] = slot
        if isin != NOT_AVAILABLE:
            seen_isins[isin] = slot
        unique_rows.append(row)

    return unique_rows, duplicates


def _write_atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    safe_replace(tmp, path)


def run_phase1_pipeline(
    *,
    refresh: bool = False,
    raw_dir: Path = RAW_DATA_DIR,
    csv_path: Path = CLEANED_CSV_PATH,
    sources_path: Path = SOURCES_CREDITS_PATH,
    report_path: Path = VALIDATION_REPORT_PATH,
    supplied_slots: list[tuple[int, str]] = SUPPLIED_GROWW_SLOTS,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Load, deduplicate, clean, validate, and export the Phase 1 Groww dataset."""
    unique_slots, duplicate_entries = deduplicate_slots(supplied_slots)

    now_ist = datetime.now(IST)
    fetch_date = now_ist.strftime("%Y-%m-%d")
    fetch_ts = now_ist.isoformat(timespec="seconds")

    parsed_rows: list[dict[str, str]] = []
    for slot, url in unique_slots:
        slug = url.rstrip("/").split("/")[-1]
        html_path = raw_dir / f"{slug}.html"
        if refresh or not html_path.exists():
            fetch_raw_html(url, html_path)
        mf_data = extract_mf_server_data(html_path)
        parsed_rows.append(
            clean_fund_record(
                mf_data,
                slot=slot,
                url=url,
                fetch_date=fetch_date,
                fetch_timestamp=fetch_ts,
            )
        )

    rows, duplicate_entries = _deduplicate_by_identifiers(parsed_rows, duplicate_entries)
    if not rows:
        raise RuntimeError("No valid mutual fund rows extracted; aborting export.")

    # Atomic CSV export
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=DATA_DICTIONARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    safe_replace(tmp_csv, csv_path)

    # Sources and credits export
    source_lines = [
        "FundCompare — Data Sources and Credits",
        "=" * 45,
        f"Retrieval Timestamp (IST): {fetch_ts}",
        "Exclusive Data Provider: Groww (https://groww.in)",
        "",
        "Supplied Mutual Fund URLs:",
    ]
    dup_slots = {d["slot"]: d for d in duplicate_entries}
    for slot, url in supplied_slots:
        if slot in dup_slots:
            source_lines.append(
                f"  {slot}. {url}  [DUPLICATE of Mutual Fund {dup_slots[slot]['duplicate_of_slot']} — excluded from cleaned CSV; Fund {slot} URL pending]"
            )
        else:
            source_lines.append(f"  {slot}. {url}")

    source_lines.extend(["", "Loaded Unique Funds Summary:"])
    for row in rows:
        source_lines.append(
            f"  - Slot {row['fund_slot']}: {row['scheme_name']} (ISIN: {row['isin']}, Scheme Code: {row['scheme_code']})"
        )
        source_lines.append(f"    Source URL: {row['source_url']}")
        source_lines.append(
            f"    Dates: NAV as of {row['nav_date']} | Expense Ratio as of {row['expense_ratio_as_of_date']} | Portfolio as of {row['portfolio_as_of_date']}"
        )

    source_lines.extend(
        [
            "",
            "Data Handling Notes:",
            "  - All financial figures are sourced strictly from the Groww pages listed above.",
            "  - Unavailable or blocked fields (e.g., 5Y return for funds <5 years old, blocked lump sum for HDFC Defence Fund) are stored as 'Not Available', never as 0.",
            "  - HDFC Equity Fund Direct Growth URL (https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth) corresponds to the renamed scheme 'HDFC Flexi Cap Direct Plan Growth'.",
            "  - Mutual Fund 5 duplicates Mutual Fund 4's URL and is flagged as pending until a distinct 5th Groww URL is supplied.",
            "",
        ]
    )
    _write_atomic_text(sources_path, "\n".join(source_lines))

    # Validation report export
    validation_records = []
    for row in rows:
        missing = [k for k, v in row.items() if v == NOT_AVAILABLE]
        validation_records.append(
            {
                "fund_id": row["fund_id"],
                "scheme_name": row["scheme_name"],
                "scheme_code": row["scheme_code"],
                "isin": row["isin"],
                "source_url": row["source_url"],
                "missing_fields": missing,
                "missing_count": len(missing),
            }
        )

    report = {
        "dataset_name": "FundCompare Groww Mutual Funds Dataset",
        "last_updated_date": fetch_date,
        "last_updated_timestamp": fetch_ts,
        "supplied_url_count": len(supplied_slots),
        "unique_loaded_funds_count": len(rows),
        "expected_unique_funds_count": max(5, len(rows)),
        "duplicate_urls_detected": duplicate_entries,
        "fund_5_status": (
            "Pending — supplied URL duplicates Mutual Fund 4"
            if any(d["slot"] == 5 for d in duplicate_entries)
            else "Loaded"
        ),
        "all_loaded_funds_unique": (
            len({r["isin"] for r in rows}) == len(rows)
            and len({r["scheme_code"] for r in rows}) == len(rows)
        ),
        "missing_value_representation": NOT_AVAILABLE,
        "currency_unit_nav_sip_lumpsum": "INR",
        "currency_unit_aum": "INR Crores",
        "date_format": "YYYY-MM-DD",
        "loaded_funds": validation_records,
    }
    _write_atomic_text(report_path, json.dumps(report, indent=2) + "\n")
    return rows, report


def load_cleaned_funds(csv_path: Path = CLEANED_CSV_PATH) -> list[dict[str, str]]:
    """Read cleaned fund records from data/processed/funds_cleaned.csv."""
    with csv_path.open("r", encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FundCompare Phase 1 data pipeline.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download raw HTML snapshots from Groww before cleaning.",
    )
    args = parser.parse_args()

    rows, report = run_phase1_pipeline(refresh=args.refresh)
    print(f"Row count: {len(rows)} unique funds (out of {report['supplied_url_count']} supplied slots)")
    print(f"Columns: {len(DATA_DICTIONARY_COLUMNS)}")
    print(f"Saved to: {CLEANED_CSV_PATH}")


if __name__ == "__main__":
    main()
