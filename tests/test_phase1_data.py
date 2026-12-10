"""Phase 1 tests covering data loading, cleaning, standardization, and EC-01..EC-11."""

import csv
import json
from pathlib import Path

import pytest

from src.config import (
    CLEANED_CSV_PATH,
    DATA_DICTIONARY_COLUMNS,
    NOT_AVAILABLE,
    SOURCES_CREDITS_PATH,
    VALIDATION_REPORT_PATH,
)
from src.phase1_data_loader import (
    clean_fund_record,
    clean_str,
    deduplicate_slots,
    extract_mf_server_data,
    format_decimal,
    load_cleaned_funds,
    parse_date_iso,
)


def test_ec01_duplicate_slot_5_excluded_and_flagged():
    rows = load_cleaned_funds(CLEANED_CSV_PATH)
    report = json.loads(VALIDATION_REPORT_PATH.read_text(encoding="utf-8"))

    assert len(rows) == 4
    assert report["supplied_url_count"] == 5
    assert report["unique_loaded_funds_count"] == 4
    assert report["all_loaded_funds_unique"] is True
    assert len(report["duplicate_urls_detected"]) == 1
    assert report["duplicate_urls_detected"][0]["slot"] == 5
    assert report["duplicate_urls_detected"][0]["duplicate_of_slot"] == 4


def test_ec02_uniqueness_across_identifiers():
    rows = load_cleaned_funds(CLEANED_CSV_PATH)
    assert len({r["fund_id"] for r in rows}) == len(rows)
    assert len({r["scheme_code"] for r in rows}) == len(rows)
    assert len({r["isin"] for r in rows}) == len(rows)


def test_ec03_renamed_scheme_preserves_legacy_alias():
    rows = {r["fund_id"]: r for r in load_cleaned_funds(CLEANED_CSV_PATH)}
    flexi = rows["hdfc-equity-fund-direct-growth"]
    assert flexi["scheme_name"] == "HDFC Flexi Cap Direct Plan Growth"
    assert "HDFC Equity Fund" in flexi["aliases"]


def test_ec04_blocked_lumpsum_is_not_zero():
    rows = {r["fund_id"]: r for r in load_cleaned_funds(CLEANED_CSV_PATH)}
    defence = rows["hdfc-defence-fund-direct-growth"]
    assert defence["min_lumpsum_inr"] == NOT_AVAILABLE
    assert defence["lumpsum_status"] == "Blocked / Not Available"


def test_ec05_young_fund_5y_return_is_not_available():
    rows = {r["fund_id"]: r for r in load_cleaned_funds(CLEANED_CSV_PATH)}
    defence = rows["hdfc-defence-fund-direct-growth"]
    assert defence["return_5y_pct"] == NOT_AVAILABLE


def test_ec06_ec07_active_managers_and_current_riskometer():
    rows = {r["fund_id"]: r for r in load_cleaned_funds(CLEANED_CSV_PATH)}
    flexi = rows["hdfc-equity-fund-direct-growth"]
    assert flexi["fund_manager"] not in ("", NOT_AVAILABLE)
    assert "Prashant Jain" not in flexi["fund_manager"]
    assert flexi["risk_level"] == "Very High"


def test_ec08_utc_to_ist_date_conversion():
    assert parse_date_iso("2026-10-30T18:30:00.000Z", utc_to_ist=True) == "2026-10-31"
    assert parse_date_iso("07-Dec-2026") == "2026-12-07"


def test_ec10_malformed_numbers_and_missing_dates():
    assert format_decimal("--") == NOT_AVAILABLE
    assert format_decimal(float("nan")) == NOT_AVAILABLE
    assert clean_str("--") == NOT_AVAILABLE
    assert parse_date_iso("bad-date") == NOT_AVAILABLE


def test_ec11_missing_next_data_raises_value_error(tmp_path: Path):
    bad_html = tmp_path / "broken.html"
    bad_html.write_text("<html><body>Blocked</body></html>", encoding="utf-8")
    with pytest.raises(ValueError, match="__NEXT_DATA__"):
        extract_mf_server_data(bad_html)


def test_schema_columns_and_no_blank_cells():
    with CLEANED_CSV_PATH.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        assert reader.fieldnames == DATA_DICTIONARY_COLUMNS
        rows = list(reader)

    assert len(rows) == 4
    for row in rows:
        for col, val in row.items():
            assert val != "", f"Blank cell in {row['fund_id']}.{col}"
            assert val is not None
    assert SOURCES_CREDITS_PATH.is_file()


def test_deduplicate_slots_helper():
    unique, dups = deduplicate_slots(
        [
            (1, "https://groww.in/mutual-funds/a"),
            (2, "https://groww.in/mutual-funds/a/"),
        ]
    )
    assert len(unique) == 1
    assert len(dups) == 1
    assert dups[0]["duplicate_of_slot"] == 1
    # Verify clean_fund_record handles missing optional fields without zeroing
    minimal = clean_fund_record(
        {"scheme_name": "Test Scheme", "fund_name": "Test", "sip_allowed": False, "lumpsum_allowed": False},
        slot=1,
        url="https://groww.in/mutual-funds/test",
        fetch_date="2026-12-08",
        fetch_timestamp="2026-12-08T13:05:00+05:30",
    )
    assert minimal["min_sip_inr"] == NOT_AVAILABLE
    assert minimal["min_lumpsum_inr"] == NOT_AVAILABLE
    assert minimal["return_5y_pct"] == NOT_AVAILABLE
