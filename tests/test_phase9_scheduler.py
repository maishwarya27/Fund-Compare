"""Phase 9 tests covering scheduler diffing, partial/full failures, Slot 5 expansion, and workflow YAML."""

import json
import re
import shutil
from pathlib import Path

from src.config import (
    CHUNKS_JSONL_PATH,
    CLEANED_CSV_PATH,
    PROJECT_ROOT,
    VALIDATION_REPORT_PATH,
)
from src.phase1_data_loader import load_cleaned_funds
from src.phase3_vector_store import get_chroma_collection
from src.phase9_scheduler import run_scheduled_refresh


def _setup_isolated_data(tmp_path: Path) -> dict[str, Path]:
    work_data = tmp_path / "data"
    work_processed = work_data / "processed"
    work_raw = work_data / "raw"
    work_processed.mkdir(parents=True)
    work_raw.mkdir(parents=True)

    for html in (PROJECT_ROOT / "data" / "raw").glob("*.html"):
        shutil.copy2(html, work_raw / html.name)

    paths = {
        "raw_dir": work_raw,
        "csv_path": work_processed / "funds_cleaned.csv",
        "chunks_path": work_processed / "fund_chunks.jsonl",
        "sources_path": work_data / "sources_and_credits.txt",
        "report_path": work_data / "validation_report.json",
        "status_path": work_data / "scheduler_status.json",
        "chroma_dir": work_data / "chroma",
    }
    shutil.copy2(CLEANED_CSV_PATH, paths["csv_path"])
    shutil.copy2(CHUNKS_JSONL_PATH, paths["chunks_path"])
    shutil.copy2(PROJECT_ROOT / "data" / "sources_and_credits.txt", paths["sources_path"])
    shutil.copy2(VALIDATION_REPORT_PATH, paths["report_path"])
    return paths


def test_scheduler_detects_changed_nav_and_upserts_without_duplicates(tmp_path: Path):
    p = _setup_isolated_data(tmp_path)

    def _changed_fetcher(url: str, dest: Path) -> None:
        slug = url.rstrip("/").split("/")[-1]
        html = (p["raw_dir"] / f"{slug}.html").read_text(encoding="utf-8")
        if slug == "hdfc-defence-fund-direct-growth":
            # Mutate NAV inside __NEXT_DATA__ JSON cleanly regardless of current value
            html = re.sub(r'"nav":\s*[0-9]+(?:\.[0-9]+)?', '"nav": 33.125', html, count=1)
        dest.write_text(html, encoding="utf-8")

    res = run_scheduled_refresh(
        fetch_live=True,
        fetcher=_changed_fetcher,
        **p,
    )
    assert res["status"] == "Healthy"
    assert res["updated_fund_records"] == 1
    assert res["reembedded"] is True
    assert res["data_changes"][0]["fund_id"] == "hdfc-defence-fund-direct-growth"
    assert "nav_inr" in res["data_changes"][0]["changed_fields"]
    assert len(res["refresh_history"]) == 1

    rows = {r["fund_id"]: r for r in load_cleaned_funds(p["csv_path"])}
    assert rows["hdfc-defence-fund-direct-growth"]["nav_inr"] == "33.125"
    assert get_chroma_collection(chroma_dir=p["chroma_dir"]).count() == 4


def test_ec46_partial_fetch_failure_preserves_valid_data(tmp_path: Path):
    p = _setup_isolated_data(tmp_path)
    before_csv = p["csv_path"].read_bytes()

    def _partial_fail(url: str, dest: Path) -> None:
        if "hdfc-mid-cap" in url:
            raise RuntimeError("HTTP 503 for Mid Cap")
        slug = url.rstrip("/").split("/")[-1]
        shutil.copy2(p["raw_dir"] / f"{slug}.html", dest)

    res = run_scheduled_refresh(fetch_live=True, fetcher=_partial_fail, **p)
    assert "Degraded" in res["status"]
    assert res["failed_urls"] == ["https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"]
    assert res["reembedded"] is False
    assert p["csv_path"].read_bytes() == before_csv
    assert len(res["refresh_history"]) == 1


def test_ec48_unique_slot_5_addition_updates_to_five_without_duplicates(tmp_path: Path):
    p = _setup_isolated_data(tmp_path)
    slots_with_5 = [
        (1, "https://groww.in/mutual-funds/hdfc-defence-fund-direct-growth"),
        (2, "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth"),
        (3, "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"),
        (4, "https://groww.in/mutual-funds/hdfc-short-term-fund-direct-plan-growth"),
        (5, "https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth"),
    ]

    def _fetcher_with_5th(url: str, dest: Path) -> None:
        slug = url.rstrip("/").split("/")[-1]
        if slug == "hdfc-small-cap-fund-direct-growth":
            base_html = (p["raw_dir"] / "hdfc-mid-cap-fund-direct-growth.html").read_text(encoding="utf-8")
            # Customize scheme identifiers for a distinct 5th fund
            base_html = base_html.replace('"scheme_code":"118989"', '"scheme_code":"130503"')
            base_html = base_html.replace('"isin":"INF179K01XQ0"', '"isin":"INF179KA1RW5"')
            base_html = base_html.replace(
                '"scheme_name":"HDFC Mid Cap Fund Direct Growth"',
                '"scheme_name":"HDFC Small Cap Fund Direct Growth"',
            )
            base_html = base_html.replace(
                '"fund_name":"HDFC Mid Cap Fund"',
                '"fund_name":"HDFC Small Cap Fund"',
            )
            dest.write_text(base_html, encoding="utf-8")
            return
        shutil.copy2(p["raw_dir"] / f"{slug}.html", dest)

    res = run_scheduled_refresh(
        fetch_live=True,
        fetcher=_fetcher_with_5th,
        supplied_slots=slots_with_5,
        **p,
    )
    assert res["status"] == "Healthy"
    assert res["loaded_funds_count"] == 5
    assert res["reembedded"] is True
    assert len(load_cleaned_funds(p["csv_path"])) == 5
    assert get_chroma_collection(chroma_dir=p["chroma_dir"]).count() == 5
    report = json.loads(p["report_path"].read_text(encoding="utf-8"))
    assert report["fund_5_status"] == "Loaded"


def test_github_actions_workflow_configuration():
    wf_path = PROJECT_ROOT / ".github" / "workflows" / "refresh_data.yml"
    assert wf_path.is_file()
    content = wf_path.read_text(encoding="utf-8")
    assert "schedule:" in content
    assert "cron: '30 7 * * 0'" in content
    assert "workflow_dispatch:" in content
    assert "python-version: '3.11'" in content
    assert "python -m src.phase9_scheduler" in content
    assert "pytest -v" in content
