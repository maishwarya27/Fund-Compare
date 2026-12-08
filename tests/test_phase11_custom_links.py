"""Phase 11 tests for adding and removing custom Groww mutual fund dataset links."""

import json
import shutil
from pathlib import Path

import pytest

from src.config import RAW_DATA_DIR
from src.phase11_custom_sources import validate_groww_fund_url
from src.server import create_app


def _write_fake_groww_html(
    dest_path: Path,
    *,
    scheme_name: str,
    slug: str,
    fund_name: str,
    scheme_code: str = "999001",
    isin: str = "INF999Z01001",
) -> None:
    payload = {
        "props": {
            "pageProps": {
                "mfServerSideData": {
                    "scheme_name": scheme_name,
                    "fund_name": fund_name,
                    "fund_house": "Custom AMC",
                    "scheme_code": scheme_code,
                    "isin": isin,
                    "plan_type": "Direct",
                    "scheme_type": "Growth",
                    "category": "Equity",
                    "sub_category": "Flexi Cap",
                    "start_date": "2013-05-24",
                    "nav": 84.5123,
                    "nav_date": "2026-12-07",
                    "aum": 78500.25,
                    "expense_ratio": "0.63",
                    "expense_ratio_as_of": "2026-12-04",
                    "risk": "Very High",
                    "sip_allowed": True,
                    "min_sip_investment": 1000,
                    "lumpsum_allowed": True,
                    "min_investment_amount": 1000,
                    "exit_load": "2% within 365 days",
                    "exit_load_as_of": "2026-12-04",
                    "stamp_duty": "0.005%",
                    "benchmark": "NIFTY 500 TRI",
                    "fund_manager": "Rajeev Thakkar",
                    "return_stats": [
                        {
                            "return1m": 1.2,
                            "return3m": 4.5,
                            "return6m": 8.9,
                            "return1y": 19.4,
                            "return3y": 21.1,
                            "return5y": 23.8,
                            "return_since_launch": 20.1,
                            "as_on_date": "2026-12-07",
                        }
                    ],
                    "holdings": [
                        {
                            "company_name": "HDFC Bank Ltd.",
                            "instrument_name": "Equity",
                            "sector_name": "Financial Services",
                            "corpus_per": 8.15,
                            "portfolio_date": "2026-10-31T00:00:00Z",
                        }
                    ],
                }
            }
        }
    }
    html = f'<html><head></head><body><script id="__NEXT_DATA__" type="application/json">{json.dumps(payload)}</script></body></html>'
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(html, encoding="utf-8")


def test_validate_groww_fund_url_accepts_groww_and_rejects_invalid():
    norm = validate_groww_fund_url(
        "https://www.groww.in/mutual-funds/parag-parikh-flexi-cap-fund-direct-growth/?tab=overview"
    )
    assert norm == "https://groww.in/mutual-funds/parag-parikh-flexi-cap-fund-direct-growth"

    with pytest.raises(ValueError):
        validate_groww_fund_url("https://www.valueresearchonline.com/funds/123")

    with pytest.raises(ValueError):
        validate_groww_fund_url("https://groww.in/stocks/reliance-industries")


def test_api_add_and_remove_custom_fund_link_e2e(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for html_file in RAW_DATA_DIR.glob("*.html"):
        shutil.copy2(html_file, raw_dir / html_file.name)

    def _mock_fetcher(url: str, dest: Path) -> None:
        slug = url.rstrip("/").split("/")[-1]
        cached = raw_dir / f"{slug}.html"
        if cached.is_file():
            shutil.copy2(cached, dest)
            return
        if "parag-parikh" in slug:
            _write_fake_groww_html(
                dest,
                scheme_name="Parag Parikh Flexi Cap Fund Direct Growth",
                slug=slug,
                fund_name="Parag Parikh Flexi Cap",
            )
            return
        if "sbi-contra" in slug:
            _write_fake_groww_html(
                dest,
                scheme_name="SBI Contra Fund Direct Growth",
                slug=slug,
                fund_name="SBI Contra",
                scheme_code="999002",
                isin="INF999Z01002",
            )
            return
        raise RuntimeError(f"404 Not Found: {url}")

    client = create_app(
        raw_dir=raw_dir,
        csv_path=tmp_path / "funds_cleaned.csv",
        chunks_path=tmp_path / "fund_chunks.jsonl",
        sources_path=tmp_path / "sources.txt",
        chroma_dir=tmp_path / "chroma",
        report_path=tmp_path / "validation_report.json",
        status_path=tmp_path / "scheduler_status.json",
        custom_path=tmp_path / "custom_slots.json",
        fetcher=_mock_fetcher,
    ).test_client()

    # Initialize base 4 funds via cached refresh
    init_resp = client.post("/api/scheduler/refresh", json={"mode": "cached"})
    assert init_resp.status_code == 200
    assert client.get("/api/funds").get_json()["loaded_count"] == 4

    # Add 5th custom link (replaces pending duplicate Slot 5)
    add_5 = client.post(
        "/api/funds/add-link",
        json={"url": "https://groww.in/mutual-funds/parag-parikh-flexi-cap-fund-direct-growth"},
    )
    assert add_5.status_code == 200
    funds_after_5 = client.get("/api/funds").get_json()
    assert funds_after_5["loaded_count"] == 5
    assert funds_after_5["pending_slots"] == []
    custom_entries = [f for f in funds_after_5["funds"] if f["is_custom"]]
    assert len(custom_entries) == 1
    assert custom_entries[0]["fund_id"] == "parag-parikh-flexi-cap-fund-direct-growth"

    # Adding duplicate returns 409
    dup_resp = client.post(
        "/api/funds/add-link",
        json={"url": "https://groww.in/mutual-funds/parag-parikh-flexi-cap-fund-direct-growth"},
    )
    assert dup_resp.status_code == 409

    # Add 6th custom link beyond Slot 5
    add_6 = client.post(
        "/api/funds/add-link",
        json={"url": "https://groww.in/mutual-funds/sbi-contra-fund-direct-growth"},
    )
    assert add_6.status_code == 200
    funds_after_6 = client.get("/api/funds").get_json()
    assert funds_after_6["loaded_count"] == 6
    assert client.get("/api/health").get_json()["chroma_documents"] == 6

    # Invalid/broken URL fails safely without corrupting existing 6 funds
    bad_resp = client.post(
        "/api/funds/add-link",
        json={"url": "https://groww.in/mutual-funds/nonexistent-test-fund-xyz"},
    )
    assert bad_resp.status_code == 400
    assert client.get("/api/funds").get_json()["loaded_count"] == 6

    # Remove 6th custom link cleanly and prune ChromaDB back to 5 docs
    rem_resp = client.post(
        "/api/funds/remove-link",
        json={"url": "https://groww.in/mutual-funds/sbi-contra-fund-direct-growth"},
    )
    assert rem_resp.status_code == 200
    assert client.get("/api/funds").get_json()["loaded_count"] == 5
    assert client.get("/api/health").get_json()["chroma_documents"] == 5
