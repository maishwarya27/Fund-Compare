"""Phase 2 tests for structured 1-document-per-fund chunking."""

from pathlib import Path

import pytest

from src.config import CHUNKS_JSONL_PATH, NOT_AVAILABLE
from src.phase2_chunker import (
    REQUIRED_METADATA_KEYS,
    REQUIRED_SECTION_HEADERS,
    load_fund_chunks,
    run_phase2_chunking,
)


def test_chunk_count_matches_unique_funds():
    chunks = load_fund_chunks(CHUNKS_JSONL_PATH)
    assert len(chunks) == 4
    assert len({c["id"] for c in chunks}) == 4


def test_each_chunk_has_all_nine_sections_and_metadata():
    chunks = load_fund_chunks(CHUNKS_JSONL_PATH)
    for chunk in chunks:
        assert chunk["id"] == chunk["metadata"]["fund_id"]
        for header in REQUIRED_SECTION_HEADERS:
            assert header in chunk["text"], f"Missing section '{header}' in {chunk['id']}"
        for key in REQUIRED_METADATA_KEYS:
            val = chunk["metadata"].get(key)
            assert isinstance(val, str) and val.strip(), f"Missing metadata '{key}' in {chunk['id']}"


def test_not_available_and_exact_figures_preserved():
    from src.phase1_data_loader import load_cleaned_funds
    from src.config import CLEANED_CSV_PATH
    rows = {r["fund_id"]: r for r in load_cleaned_funds(CLEANED_CSV_PATH)}
    chunks = {c["id"]: c for c in load_fund_chunks(CHUNKS_JSONL_PATH)}

    d_row = rows["hdfc-defence-fund-direct-growth"]
    defence_text = chunks["hdfc-defence-fund-direct-growth"]["text"]
    assert f"NAV: INR {d_row['nav_inr']} (As of {d_row['nav_date']})" in defence_text
    assert "5Y: Not Available" in defence_text
    assert f"Min Lump Sum: {NOT_AVAILABLE}" in defence_text

    f_row = rows["hdfc-equity-fund-direct-growth"]
    flexi_text = chunks["hdfc-equity-fund-direct-growth"]["text"]
    assert "Former Name: HDFC Equity Fund" in flexi_text
    assert f"Expense Ratio: {f_row['expense_ratio_pct']}% (As of {f_row['expense_ratio_as_of_date']})" in flexi_text


def test_empty_or_missing_csv_raises(tmp_path: Path):
    missing_csv = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError):
        run_phase2_chunking(csv_path=missing_csv, output_path=tmp_path / "out.jsonl")

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("fund_id,fund_name\n", encoding="utf-8")
    with pytest.raises(ValueError):
        run_phase2_chunking(csv_path=empty_csv, output_path=tmp_path / "out.jsonl")
