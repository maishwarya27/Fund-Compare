"""Phase 7/11: Lightweight Flask server connecting UI/index.html to the FundCompare backend."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CHUNKS_JSONL_PATH,
    CLEANED_CSV_PATH,
    NOT_AVAILABLE,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SCHEDULER_STATUS_PATH,
    SOURCES_CREDITS_PATH,
    VALIDATION_REPORT_PATH,
)
from src.phase1_data_loader import fetch_raw_html, load_cleaned_funds
from src.phase3_vector_store import ensure_vector_store_ready
from src.phase5_generator import DISCLAIMER_TEXT
from src.phase6_guardrails import run_guarded_comparison
from src.phase9_scheduler import get_scheduler_status, run_scheduled_refresh
from src.phase10_agent import AGENT_DISCLAIMER_TEXT, run_agent_qa
from src.phase11_custom_sources import (
    CUSTOM_SLOTS_PATH,
    add_custom_fund_url,
    build_effective_slots,
    load_custom_links,
    remove_custom_fund_url,
)

UI_DIR = PROJECT_ROOT / "UI"


def create_app(
    *,
    ui_dir: Path = UI_DIR,
    raw_dir: Path = RAW_DATA_DIR,
    csv_path: Path = CLEANED_CSV_PATH,
    chunks_path: Path = CHUNKS_JSONL_PATH,
    sources_path: Path = SOURCES_CREDITS_PATH,
    chroma_dir: Path = CHROMA_DIR,
    report_path: Path = VALIDATION_REPORT_PATH,
    status_path: Path = SCHEDULER_STATUS_PATH,
    custom_path: Path = CUSTOM_SLOTS_PATH,
    fetcher: Any = fetch_raw_html,
    groq_client: Any | None = None,
) -> Flask:
    """Create and configure the FundCompare Flask application."""
    flask_app = Flask(__name__, static_folder=str(ui_dir), static_url_path="/static")
    flask_app.config["JSON_SORT_KEYS"] = False

    @flask_app.after_request
    def _add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return response

    @flask_app.get("/")
    def serve_index():
        return send_from_directory(str(ui_dir), "index.html")

    @flask_app.get("/api/health")
    def api_health():
        try:
            collection = ensure_vector_store_ready(
                chunks_path=chunks_path,
                chroma_dir=chroma_dir,
                collection_name=CHROMA_COLLECTION_NAME,
            )
            rows = load_cleaned_funds(csv_path) if csv_path.is_file() else []
            return jsonify(
                {
                    "status": "ok",
                    "funds_loaded": len(rows),
                    "chroma_documents": collection.count(),
                }
            )
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @flask_app.get("/api/funds")
    def api_funds():
        if not csv_path.is_file():
            return jsonify({"status": "error", "message": "Cleaned dataset not found."}), 500

        rows = load_cleaned_funds(csv_path)
        report = (
            json.loads(report_path.read_text(encoding="utf-8"))
            if report_path.is_file()
            else {"duplicate_urls_detected": [], "expected_unique_funds_count": 5}
        )

        pending_slots = [
            {
                "fund_slot": str(dup["slot"]),
                "fund_id": None,
                "fund_name": f"Mutual Fund {dup['slot']}",
                "scheme_name": f"Mutual Fund {dup['slot']} — URL Pending",
                "is_loaded": False,
                "status": f"Unavailable — Duplicates Slot {dup['duplicate_of_slot']}",
                "nav_inr": NOT_AVAILABLE,
                "nav_date": NOT_AVAILABLE,
                "expense_ratio_pct": NOT_AVAILABLE,
                "risk_level": NOT_AVAILABLE,
                "category": NOT_AVAILABLE,
                "sub_category": NOT_AVAILABLE,
                "source_url": None,
            }
            for dup in (report.get("duplicate_urls_detected") or [])
        ]

        custom_set = set(load_custom_links(custom_path))
        loaded = [
            {
                **row,
                "is_loaded": True,
                "status": "Loaded",
                "is_custom": row["source_url"].rstrip("/") in custom_set,
            }
            for row in rows
        ]
        return jsonify(
            {
                "status": "ok",
                "loaded_count": len(loaded),
                "expected_count": int(report.get("expected_unique_funds_count", 5)),
                "custom_links_count": len(custom_set),
                "funds": loaded,
                "pending_slots": pending_slots,
                "last_updated_date": report.get("last_updated_date", NOT_AVAILABLE),
                "last_updated_timestamp": report.get("last_updated_timestamp", NOT_AVAILABLE),
            }
        )

    @flask_app.post("/api/funds/add-link")
    def api_add_fund_link():
        payload = request.get_json(silent=True) or {}
        url = str(payload.get("url") or "").strip()
        if not url:
            return jsonify({"status": "invalid_request", "message": "Provide a Groww mutual fund 'url'."}), 400
        try:
            res = add_custom_fund_url(
                url,
                fetcher=fetcher,
                custom_path=custom_path,
                raw_dir=raw_dir,
                csv_path=csv_path,
                chunks_path=chunks_path,
                sources_path=sources_path,
                report_path=report_path,
                status_path=status_path,
                chroma_dir=chroma_dir,
            )
            code = 200 if res["status"] == "ok" else 409
            return jsonify(res), code
        except ValueError as exc:
            return jsonify({"status": "error", "message": str(exc)}), 400

    @flask_app.post("/api/funds/remove-link")
    def api_remove_fund_link():
        payload = request.get_json(silent=True) or {}
        url = str(payload.get("url") or "").strip()
        if not url:
            return jsonify({"status": "invalid_request", "message": "Provide a custom Groww fund 'url' to remove."}), 400
        res = remove_custom_fund_url(
            url,
            custom_path=custom_path,
            raw_dir=raw_dir,
            csv_path=csv_path,
            chunks_path=chunks_path,
            sources_path=sources_path,
            report_path=report_path,
            status_path=status_path,
            chroma_dir=chroma_dir,
        )
        code = 200 if res["status"] == "ok" else 404
        return jsonify(res), code

    @flask_app.post("/api/compare")
    def api_compare():
        payload = request.get_json(silent=True)
        if payload is None or not isinstance(payload, dict):
            return (
                jsonify(
                    {
                        "status": "invalid_request",
                        "summary": "Invalid JSON payload. Provide 'query' and/or 'selected_fund_ids'.",
                        "records": [],
                        "sources": [],
                    }
                ),
                400,
            )

        query = str(payload.get("query") or "").strip()
        raw_selected = payload.get("selected_fund_ids")
        selected_ids: list[str] | None = None
        if isinstance(raw_selected, list) and len(raw_selected) > 0:
            selected_ids = [str(fid).strip() for fid in raw_selected if str(fid).strip()]

        # Ensure vector store is ready on cold start if non-default paths are injected
        if chroma_dir != CHROMA_DIR or chunks_path != CHUNKS_JSONL_PATH:
            ensure_vector_store_ready(chunks_path=chunks_path, chroma_dir=chroma_dir)

        result = run_guarded_comparison(
            query,
            selected_fund_ids=selected_ids,
            groq_client=groq_client,
            csv_path=csv_path,
        )
        return jsonify(
            {
                **result,
                "disclaimer": DISCLAIMER_TEXT,
            }
        )

    @flask_app.post("/api/agent")
    def api_agent():
        payload = request.get_json(silent=True)
        if payload is None or not isinstance(payload, dict):
            return (
                jsonify(
                    {
                        "status": "invalid_request",
                        "answer": "Invalid JSON payload. Provide 'question'.",
                        "steps_taken": [],
                        "sources": [],
                        "disclaimer": AGENT_DISCLAIMER_TEXT,
                    }
                ),
                400,
            )

        question = str(payload.get("question") or payload.get("query") or "").strip()
        raw_history = payload.get("history")
        history = raw_history if isinstance(raw_history, list) else []
        raw_selected = payload.get("selected_fund_ids")
        selected_ids: list[str] | None = None
        if isinstance(raw_selected, list) and len(raw_selected) > 0:
            selected_ids = [str(fid).strip() for fid in raw_selected if str(fid).strip()]

        if chroma_dir != CHROMA_DIR or chunks_path != CHUNKS_JSONL_PATH:
            ensure_vector_store_ready(chunks_path=chunks_path, chroma_dir=chroma_dir)

        result = run_agent_qa(
            question,
            history=history,
            selected_fund_ids=selected_ids,
            groq_client=groq_client,
            csv_path=csv_path,
            chroma_dir=chroma_dir,
            collection_name=CHROMA_COLLECTION_NAME,
        )
        return jsonify(result)

    @flask_app.get("/api/scheduler/status")
    def api_scheduler_status():
        status_data = get_scheduler_status(
            status_path=status_path,
            csv_path=csv_path,
            report_path=report_path,
        )
        return jsonify(status_data)

    @flask_app.post("/api/scheduler/refresh")
    def api_scheduler_refresh():
        payload = request.get_json(silent=True) or {}
        mode = str(payload.get("mode", "live")).lower()
        fetch_live = mode != "cached"
        effective_slots = build_effective_slots(custom_path=custom_path)
        status_data = run_scheduled_refresh(
            fetch_live=fetch_live,
            fetcher=fetcher,
            raw_dir=raw_dir,
            csv_path=csv_path,
            chunks_path=chunks_path,
            sources_path=sources_path,
            report_path=report_path,
            status_path=status_path,
            chroma_dir=chroma_dir,
            supplied_slots=effective_slots,
        )
        return jsonify(status_data)

    @flask_app.errorhandler(404)
    def handle_404(_err):
        if request.path.startswith("/api/"):
            return jsonify({"status": "not_found", "message": "API endpoint not found."}), 404
        return send_from_directory(str(ui_dir), "index.html")

    @flask_app.errorhandler(500)
    def handle_500(err):
        return jsonify({"status": "error", "message": f"Internal server error: {err}"}), 500

    return flask_app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
