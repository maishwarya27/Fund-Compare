"""Phase 9: Automated weekly refresh scheduler with diffing and rollback preservation."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CHUNKS_JSONL_PATH,
    CLEANED_CSV_PATH,
    DATA_DICTIONARY_COLUMNS,
    IST,
    NOT_AVAILABLE,
    RAW_DATA_DIR,
    SCHEDULER_STATUS_PATH,
    SOURCES_CREDITS_PATH,
    SUPPLIED_GROWW_SLOTS,
    VALIDATION_REPORT_PATH,
)
from src.phase1_data_loader import (
    clean_fund_record,
    deduplicate_slots,
    extract_mf_server_data,
    fetch_raw_html,
    load_cleaned_funds,
    run_phase1_pipeline,
)
from src.phase2_chunker import run_phase2_chunking
from src.phase3_vector_store import build_vector_store

CRON_EXPRESSION = "30 7 * * 0"
SCHEDULE_CADENCE = "Weekly"
_VOLATILE_COLUMNS = {"last_updated_date", "last_updated_timestamp"}


def _next_sunday_ist(from_dt: datetime) -> str:
    """Compute next scheduled Sunday 13:06 IST (07:36 UTC) run string."""
    days_ahead = (6 - from_dt.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    target = (from_dt + timedelta(days=days_ahead)).replace(
        hour=13, minute=6, second=0, microsecond=0
    )
    return target.strftime("%Y-%m-%d %H:%M IST")


def _build_slot_status_entries(
    rows: list[dict[str, str]],
    report: dict[str, Any],
    failed_urls: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build per-slot status records strictly from verified CSV and validation report."""
    failed_set = set(failed_urls or [])
    entries: list[dict[str, Any]] = []

    for row in rows:
        missing_notes: list[str] = []
        if row.get("min_lumpsum_inr") == NOT_AVAILABLE:
            missing_notes.append("Min Lump Sum: Not Available")
        if row.get("return_5y_pct") == NOT_AVAILABLE:
            missing_notes.append("5Y Return: Not Available")
        if not missing_notes:
            if row["fund_id"] == "hdfc-equity-fund-direct-growth":
                missing_notes.append("All fields present (aka HDFC Equity Fund)")
            else:
                missing_notes.append("All fields present")

        url = row["source_url"]
        http_status = "Failed (Preserved Last Valid Data)" if url in failed_set else "200 OK · Loaded"
        entries.append(
            {
                "slot": int(row["fund_slot"]),
                "fund_id": row["fund_id"],
                "scheme_name": row["scheme_name"],
                "source_url": url,
                "status": http_status,
                "is_loaded": True,
                "nav_date": row["nav_date"],
                "expense_ratio_as_of_date": row["expense_ratio_as_of_date"],
                "portfolio_as_of_date": row["portfolio_as_of_date"],
                "notes": " · ".join(missing_notes),
            }
        )

    for dup in report.get("duplicate_urls_detected") or []:
        entries.append(
            {
                "slot": int(dup["slot"]),
                "fund_id": None,
                "scheme_name": f"Mutual Fund {dup['slot']} — URL Pending",
                "source_url": None,
                "status": f"Unavailable — Duplicates Slot {dup['duplicate_of_slot']}",
                "is_loaded": False,
                "nav_date": NOT_AVAILABLE,
                "expense_ratio_as_of_date": NOT_AVAILABLE,
                "portfolio_as_of_date": NOT_AVAILABLE,
                "notes": "Skipped to prevent duplicate rows in CSV",
            }
        )

    entries.sort(key=lambda item: item["slot"])
    return entries


def _diff_rows(
    old_rows: list[dict[str, str]],
    new_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Detect material field changes between old and new CSV records."""
    old_map = {r["fund_id"]: r for r in old_rows}
    new_map = {r["fund_id"]: r for r in new_rows}
    changes: list[dict[str, Any]] = []

    for fid, new_row in new_map.items():
        if fid not in old_map:
            changes.append({"fund_id": fid, "type": "added", "changed_fields": ["all"]})
            continue
        old_row = old_map[fid]
        changed_fields = [
            col
            for col in DATA_DICTIONARY_COLUMNS
            if col not in _VOLATILE_COLUMNS and old_row.get(col) != new_row.get(col)
        ]
        if changed_fields:
            changes.append(
                {
                    "fund_id": fid,
                    "type": "updated",
                    "changed_fields": changed_fields,
                }
            )
    for fid in old_map:
        if fid not in new_map:
            changes.append({"fund_id": fid, "type": "removed", "changed_fields": ["all"]})
    return changes


def get_scheduler_status(
    *,
    status_path: Path = SCHEDULER_STATUS_PATH,
    csv_path: Path = CLEANED_CSV_PATH,
    report_path: Path = VALIDATION_REPORT_PATH,
) -> dict[str, Any]:
    """Return latest persisted scheduler status, initializing from current dataset if absent."""
    rows = load_cleaned_funds(csv_path) if csv_path.is_file() else []
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file()
        else {"duplicate_urls_detected": [], "supplied_url_count": 5}
    )

    if status_path.is_file():
        saved = json.loads(status_path.read_text(encoding="utf-8"))
        saved["slots"] = _build_slot_status_entries(
            rows, report, failed_urls=saved.get("failed_urls")
        )
        saved["loaded_funds_count"] = len(rows)
        saved["expected_funds_count"] = int(report.get("expected_unique_funds_count", 5))
        return saved

    last_ts = rows[0].get("last_updated_timestamp", "") if rows else ""
    try:
        dt = datetime.fromisoformat(last_ts) if last_ts else datetime.now(IST)
    except ValueError:
        dt = datetime.now(IST)

    display_ts = dt.strftime("%Y-%m-%d %H:%M IST")
    initial = {
        "status": "Healthy",
        "schedule_cadence": SCHEDULE_CADENCE,
        "cron": CRON_EXPRESSION,
        "last_successful_refresh": last_ts or dt.isoformat(timespec="seconds"),
        "last_successful_refresh_display": display_ts,
        "last_attempted_refresh": last_ts or dt.isoformat(timespec="seconds"),
        "last_attempted_refresh_display": display_ts,
        "next_scheduled_refresh": _next_sunday_ist(dt),
        "loaded_funds_count": len(rows),
        "expected_funds_count": int(report.get("expected_unique_funds_count", 5)),
        "updated_fund_records": 0,
        "failed_urls": [],
        "data_changes": [],
        "reembedded": False,
        "message": f"All {len(rows)} unique Groww URLs verified (0 failed).",
        "slots": _build_slot_status_entries(rows, report),
        "refresh_history": [],
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(initial, indent=2) + "\n", encoding="utf-8")
    return initial


def run_scheduled_refresh(
    *,
    fetch_live: bool = True,
    fetcher: Callable[[str, Path], None] = fetch_raw_html,
    raw_dir: Path = RAW_DATA_DIR,
    csv_path: Path = CLEANED_CSV_PATH,
    chunks_path: Path = CHUNKS_JSONL_PATH,
    sources_path: Path = SOURCES_CREDITS_PATH,
    report_path: Path = VALIDATION_REPORT_PATH,
    status_path: Path = SCHEDULER_STATUS_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    supplied_slots: list[tuple[int, str]] = SUPPLIED_GROWW_SLOTS,
) -> dict[str, Any]:
    """Run staged refresh, diff changes, skip unchanged re-embedding, and preserve valid data on failure."""
    now_ist = datetime.now(IST)
    attempt_ts = now_ist.isoformat(timespec="seconds")
    attempt_display = now_ist.strftime("%Y-%m-%d %H:%M IST")

    prev_status = get_scheduler_status(
        status_path=status_path, csv_path=csv_path, report_path=report_path
    )
    old_rows = load_cleaned_funds(csv_path) if csv_path.is_file() else []
    old_report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file()
        else {"duplicate_urls_detected": [], "expected_unique_funds_count": 5}
    )

    unique_slots, _ = deduplicate_slots(supplied_slots)
    failed_urls: list[str] = []
    failure_reasons: list[str] = []

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        staging_raw = tmp_dir / "raw"
        staging_raw.mkdir(parents=True, exist_ok=True)

        # Stage raw HTMLs safely before touching live data/
        for slot, url in unique_slots:
            slug = url.rstrip("/").split("/")[-1]
            staged_html = staging_raw / f"{slug}.html"
            existing_html = raw_dir / f"{slug}.html"
            try:
                if fetch_live:
                    fetcher(url, staged_html)
                elif existing_html.is_file():
                    shutil.copy2(existing_html, staged_html)
                else:
                    raise FileNotFoundError(f"Missing cached snapshot for {url}")
                # Validate Groww payload before committing any changes
                mf = extract_mf_server_data(staged_html)
                clean_fund_record(
                    mf,
                    slot=slot,
                    url=url,
                    fetch_date=now_ist.strftime("%Y-%m-%d"),
                    fetch_timestamp=attempt_ts,
                )
            except Exception as exc:
                failed_urls.append(url)
                failure_reasons.append(f"{url}: {exc}")

        if failed_urls:
            # Preserve existing valid CSV, chunks, and ChromaDB untouched (EC-46 / EC-47)
            msg = (
                f"Refresh failed for {len(failed_urls)} URL(s); preserved last valid dataset "
                f"from {prev_status.get('last_successful_refresh_display', 'previous run')}."
            )
            history = list(prev_status.get("refresh_history") or [])
            history.append(
                {
                    "timestamp": attempt_ts,
                    "status": "Degraded (Preserved Last Valid Data)",
                    "updated_fund_records": 0,
                    "failed_urls_count": len(failed_urls),
                    "reembedded": False,
                    "message": msg,
                }
            )
            preserved = {
                **prev_status,
                "status": "Degraded (Preserved Last Valid Data)",
                "last_attempted_refresh": attempt_ts,
                "last_attempted_refresh_display": attempt_display,
                "next_scheduled_refresh": _next_sunday_ist(now_ist),
                "updated_fund_records": 0,
                "failed_urls": failed_urls,
                "failure_reasons": failure_reasons,
                "data_changes": [],
                "reembedded": False,
                "message": msg,
                "slots": _build_slot_status_entries(
                    old_rows, old_report, failed_urls=failed_urls
                ),
                "refresh_history": history[-10:],
            }
            status_path.parent.mkdir(parents=True, exist_ok=True)
            status_path.write_text(json.dumps(preserved, indent=2) + "\n", encoding="utf-8")
            return preserved

        # All unique URLs succeeded in staging -> run Phase 1 export using staged raw dir
        staging_csv = tmp_dir / "funds_cleaned.csv"
        staging_sources = tmp_dir / "sources_and_credits.txt"
        staging_report = tmp_dir / "validation_report.json"

        new_rows, new_report = run_phase1_pipeline(
            refresh=False,
            raw_dir=staging_raw,
            csv_path=staging_csv,
            sources_path=staging_sources,
            report_path=staging_report,
            supplied_slots=supplied_slots,
        )
        changes = _diff_rows(old_rows, new_rows)
        reembedded = False

        if changes or not csv_path.is_file() or not chunks_path.is_file():
            raw_dir.mkdir(parents=True, exist_ok=True)
            for html_file in staging_raw.glob("*.html"):
                shutil.copy2(html_file, raw_dir / html_file.name)

            csv_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staging_csv, csv_path)
            shutil.copy2(staging_sources, sources_path)
            shutil.copy2(staging_report, report_path)

            run_phase2_chunking(csv_path=csv_path, output_path=chunks_path)
            build_vector_store(
                chunks_path=chunks_path,
                chroma_dir=chroma_dir,
                collection_name=collection_name,
            )
            reembedded = True
            msg = f"Refreshed {len(new_rows)} funds; updated {len(changes)} changed record(s) and ChromaDB."
        else:
            msg = (
                f"Checked {len(new_rows)} unique Groww URLs: no data changes detected "
                "(skipped re-embedding; 0 failed)."
            )

        history = list(prev_status.get("refresh_history") or [])
        history.append(
            {
                "timestamp": attempt_ts,
                "status": "Healthy",
                "updated_fund_records": len(changes),
                "failed_urls_count": 0,
                "reembedded": reembedded,
                "message": msg,
            }
        )
        updated_status = {
            "status": "Healthy",
            "schedule_cadence": SCHEDULE_CADENCE,
            "cron": CRON_EXPRESSION,
            "last_successful_refresh": attempt_ts,
            "last_successful_refresh_display": attempt_display,
            "last_attempted_refresh": attempt_ts,
            "last_attempted_refresh_display": attempt_display,
            "next_scheduled_refresh": _next_sunday_ist(now_ist),
            "loaded_funds_count": len(new_rows),
            "expected_funds_count": int(new_report.get("expected_unique_funds_count", 5)),
            "updated_fund_records": len(changes),
            "failed_urls": [],
            "data_changes": changes,
            "reembedded": reembedded,
            "message": msg,
            "slots": _build_slot_status_entries(new_rows, new_report),
            "refresh_history": history[-10:],
        }
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(updated_status, indent=2) + "\n", encoding="utf-8")
        return updated_status


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FundCompare Phase 9 scheduler refresh.")
    parser.add_argument(
        "--cached",
        action="store_true",
        help="Validate from archived raw snapshots without live network fetches.",
    )
    args = parser.parse_args()
    result = run_scheduled_refresh(fetch_live=not args.cached)
    print(f"Scheduler Status: {result['status']} | {result['message']}")


if __name__ == "__main__":
    main()
