"""Phase 4 tests for metadata-filtered hybrid retrieval and EC-17..EC-27."""

from pathlib import Path

from src.config import NOT_AVAILABLE
from src.phase4_retriever import retrieve_for_comparison


def test_ec17_empty_and_off_topic_query_returns_no_match():
    empty_res = retrieve_for_comparison("   ")
    assert empty_res["status"] == "no_match"
    assert empty_res["records"] == []

    offtopic_res = retrieve_for_comparison("family thriller")
    assert offtopic_res["status"] == "no_match"
    assert offtopic_res["records"] == []
    assert len(offtopic_res["top_scores"]) == 4


def test_ec18_single_fund_rejected():
    res = retrieve_for_comparison("Tell me about HDFC Defence Fund")
    assert res["status"] == "invalid_count"
    assert res["matched_fund_ids"] == ["hdfc-defence-fund-direct-growth"]


def test_ec19_four_funds_rejected():
    res = retrieve_for_comparison(
        "Compare HDFC Defence Fund, HDFC Equity Fund, HDFC Mid Cap Fund, and HDFC Short Term Fund"
    )
    assert res["status"] == "invalid_count"
    assert len(res["matched_fund_ids"]) == 4


def test_ec20_duplicate_alias_collapses_to_single_fund():
    res = retrieve_for_comparison("Compare HDFC Equity Fund and HDFC Flexi Cap Fund")
    assert res["status"] == "invalid_count"
    assert res["matched_fund_ids"] == ["hdfc-equity-fund-direct-growth"]


def test_ec21_ec22_unloaded_fund_and_slot_5_rejected():
    res_unloaded = retrieve_for_comparison("Compare HDFC Defence Fund and SBI Bluechip Fund")
    assert res_unloaded["status"] == "unloaded_fund"
    assert res_unloaded["records"] == []

    res_slot5 = retrieve_for_comparison("Compare HDFC Defence Fund and Fund 5")
    assert res_slot5["status"] == "unloaded_fund"
    assert res_slot5["records"] == []


def test_ec23_ec24_ec25_two_fund_legacy_alias_and_not_available():
    res = retrieve_for_comparison(
        "compare hdfc defence and hdfc equity on expense ratio, returns, and lump sum"
    )
    assert res["status"] == "ok"
    assert res["matched_fund_ids"] == [
        "hdfc-defence-fund-direct-growth",
        "hdfc-equity-fund-direct-growth",
    ]
    assert "expense_ratio" in res["requested_fields"]
    assert "returns" in res["requested_fields"]
    assert "min_lumpsum" in res["requested_fields"]

    defence, flexi = res["records"]
    assert defence["min_lumpsum_inr"] == NOT_AVAILABLE
    assert defence["return_5y_pct"] == NOT_AVAILABLE
    assert flexi["scheme_name"] == "HDFC Flexi Cap Direct Plan Growth"
    assert flexi["return_5y_pct"] != NOT_AVAILABLE


def test_three_fund_comparison_with_metadata_filter_and_sources():
    res = retrieve_for_comparison(
        "Compare HDFC Mid Cap Fund, HDFC Flexi Cap Fund and HDFC Short Term Fund on min SIP, exit load and top holdings"
    )
    assert res["status"] == "ok"
    assert len(res["records"]) == 3
    assert len(res["vector_hits"]) == 3
    assert len(res["sources"]) == 3
    assert all(s["source_url"].startswith("https://groww.in/mutual-funds/") for s in res["sources"])


def test_contradictory_metadata_filter_returns_no_match():
    res = retrieve_for_comparison(
        "Compare HDFC Defence Fund and HDFC Mid Cap Fund",
        category_filter="Debt",
    )
    assert res["status"] == "no_match"
    assert res["records"] == []


def test_ec26_chromadb_failure_returns_retrieval_error(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated ChromaDB failure")

    monkeypatch.setattr("src.phase4_retriever.ensure_vector_store_ready", _boom)
    res = retrieve_for_comparison(
        "Compare HDFC Defence Fund and HDFC Mid Cap Fund",
        chroma_dir=Path("data/chroma"),
    )
    assert res["status"] == "retrieval_error"
    assert "Simulated ChromaDB failure" in res["message"]
