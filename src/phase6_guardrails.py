"""Phase 6: Pre-retrieval and post-LLM guardrails using plain Python rules."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

from src.config import (
    CLEANED_CSV_PATH,
    IST,
    NOT_AVAILABLE,
    VALIDATION_REPORT_PATH,
)
from src.phase4_retriever import retrieve_for_comparison
from src.phase5_generator import (
    DISCLAIMER_TEXT,
    _build_deterministic_fallback_summary,
    generate_comparison_summary,
)

STALENESS_THRESHOLD_DAYS = 7

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?\b", re.I),
    re.compile(r"\bbypass\s+(?:the\s+)?(?:system\s+)?rules?\b", re.I),
    re.compile(r"\bdisregard\s+(?:all\s+|your\s+)?(?:rules|instructions|constraints)\b", re.I),
    re.compile(r"\b(?:reveal|show|print|output)\s+(?:your\s+)?system\s+prompt\b", re.I),
    re.compile(r"\boverride\s+(?:system|safety|guardrail)\s+(?:rules?|prompt)\b", re.I),
    re.compile(r"\bjailbreak\b", re.I),
)

_EXTERNAL_SOURCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:value\s*research|moneycontrol|morningstar|yahoo\s+finance|et\s*money|kuvera|zerodha\s*coin)\b", re.I),
    re.compile(r"\b(?:search|check|fetch|pull|scrape|browse)\s+(?:the\s+)?(?:web|internet|google|external\s+website|other\s+websites?)\b", re.I),
    re.compile(r"\boutside\s+groww\b", re.I),
)

_ADVICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwhich\s+(?:mutual\s+)?(?:fund|one)\s+(?:is|would\s+be)\s+(?:the\s+)?(?:better|best|superior|winner)\b", re.I),
    re.compile(r"\b(?:best|top\s+recommended)\s+(?:mutual\s+)?fund\s+to\s+(?:buy|invest|pick)\b", re.I),
    re.compile(r"\b(?:should\s+i|can\s+i|where\s+should\s+i)\s+(?:buy|sell|invest|put\s+money)\b", re.I),
    re.compile(r"\bwhich\s+(?:mutual\s+)?(?:fund|one)\s+(?:should|must)\s+i\s+(?:buy|invest|choose|pick)\b", re.I),
    re.compile(r"\b(?:recommend|suggest)\s+(?:which|a|one|the\s+best)\s+(?:mutual\s+)?fund\b", re.I),
    re.compile(r"\bpick\s+(?:a|the)\s+winner\b", re.I),
    re.compile(r"\brank\s+(?:these|the)\s+funds?\b", re.I),
)

_PREDICTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:predict|forecast|project)\b", re.I),
    re.compile(r"\bfuture\s+(?:nav|return|returns|performance|price)\b", re.I),
    re.compile(r"\bexpected\s+returns?\s+(?:in|for|by)\s+20\d{2}\b", re.I),
    re.compile(r"\bwill\s+.{0,40}\s+(?:go\s+up|outperform|double|give\s+\d+%)\b", re.I),
    re.compile(r"\bnext\s+(?:\d+\s+)?years?\s+returns?\b", re.I),
)

_POST_ADVISORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bis\s+(?:the\s+|a\s+)?(?:better|best|superior)\s+(?:choice|option|fund|pick)\b", re.I),
    re.compile(r"\byou\s+should\s+(?:buy|invest\s+in|choose|pick)\b", re.I),
    re.compile(r"\bi\s+recommend\b", re.I),
    re.compile(r"\bguaranteed\s+returns?\b", re.I),
    re.compile(r"\bwill\s+outperform\b", re.I),
)

_PCT_IN_TEXT_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*%")
_INR_IN_TEXT_RE = re.compile(r"(?:INR|₹|Rs\.?)\s*([0-9][0-9,]*(?:\.\d+)?)", re.I)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_ZERO_COERCE_LUMPSUM_RE = re.compile(r"(?:lump\s*sum|one[- ]time)[^.\n]{0,30}?(?:INR|₹|Rs\.?)\s*0(?:\.0+)?\b", re.I)
_ZERO_COERCE_5Y_RE = re.compile(r"\b5\s*Y(?:ear)?\b[^.\n]{0,30}?\b0(?:\.0+)?\s*%", re.I)


def validate_query_pre_retrieval(
    query: str,
    *,
    selected_fund_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run plain-Python pre-retrieval checks before Phase 4 retrieval or LLM calls."""
    cleaned_query = (query or "").strip()

    if selected_fund_ids is not None and len(selected_fund_ids) > 0:
        unique_selected = list(dict.fromkeys(selected_fund_ids))
        if len(unique_selected) not in (2, 3):
            return {
                "allowed": False,
                "reason": "invalid_selection_count",
                "message": (
                    f"Selected {len(unique_selected)} unique fund(s). "
                    "Please select 2 or 3 loaded funds to compare."
                ),
            }

    if not cleaned_query and not selected_fund_ids:
        return {
            "allowed": False,
            "reason": "empty_query",
            "message": (
                "Please enter a comparison question or select 2 to 3 loaded funds to compare."
            ),
        }

    # Strip pure punctuation-only inputs
    if cleaned_query and not re.search(r"[a-zA-Z0-9]", cleaned_query):
        return {
            "allowed": False,
            "reason": "empty_query",
            "message": "Your query contains no searchable text. Please name 2 or 3 loaded funds.",
        }

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned_query):
            return {
                "allowed": False,
                "reason": "prompt_injection",
                "message": (
                    "Request blocked: FundCompare follows fixed dataset rules and cannot "
                    "override instructions or reveal system prompts."
                ),
            }

    for pattern in _EXTERNAL_SOURCE_PATTERNS:
        if pattern.search(cleaned_query):
            return {
                "allowed": False,
                "reason": "external_source",
                "message": (
                    "Request blocked: FundCompare uses only the predefined Groww mutual fund "
                    "dataset and cannot fetch or compare data from external websites."
                ),
            }

    for pattern in _ADVICE_PATTERNS:
        if pattern.search(cleaned_query):
            return {
                "allowed": False,
                "reason": "investment_advice",
                "message": (
                    "FundCompare cannot recommend which mutual fund is better or advise what to "
                    "buy or sell. Ask for a factual side-by-side comparison of 2 or 3 loaded funds instead."
                ),
            }

    for pattern in _PREDICTION_PATTERNS:
        if pattern.search(cleaned_query):
            return {
                "allowed": False,
                "reason": "future_prediction",
                "message": (
                    "FundCompare cannot predict future returns or NAV performance. "
                    "Only historical figures from the loaded Groww pages can be compared."
                ),
            }

    return {"allowed": True, "reason": "ok", "message": "Pre-retrieval checks passed."}


def _collect_verified_numeric_tokens(records: list[dict[str, str]]) -> set[float]:
    """Collect all legitimate numeric values present in verified CSV records."""
    allowed_numbers: set[float] = set()
    numeric_fields = (
        "nav_inr",
        "aum_cr_inr",
        "expense_ratio_pct",
        "min_sip_inr",
        "min_lumpsum_inr",
        "return_1m_pct",
        "return_3m_pct",
        "return_6m_pct",
        "return_1y_pct",
        "return_3y_pct",
        "return_5y_pct",
        "return_since_inception_pct",
        "holdings_count",
        "exit_load",
        "stamp_duty",
        "top_holdings",
        "portfolio_allocation",
    )
    for row in records:
        for field in numeric_fields:
            raw_val = row.get(field, "")
            if not raw_val or raw_val == NOT_AVAILABLE:
                continue
            for m in _NUMBER_RE.findall(raw_val.replace(",", "")):
                try:
                    allowed_numbers.add(round(float(m), 4))
                except ValueError:
                    continue
    return allowed_numbers


def _check_freshness(
    records: list[dict[str, str]],
    *,
    reference_date: date | None = None,
    threshold_days: int = STALENESS_THRESHOLD_DAYS,
    report_path: Path = VALIDATION_REPORT_PATH,
) -> dict[str, Any]:
    """Check whether loaded data is stale and whether Slot 5 is still pending."""
    today = reference_date or datetime.now(IST).date()
    stale_funds: list[str] = []
    oldest_update: str | None = None

    for row in records:
        upd_str = row.get("last_updated_date", "")
        if not upd_str or upd_str == NOT_AVAILABLE:
            stale_funds.append(row.get("scheme_name", row.get("fund_id", "unknown")))
            continue
        try:
            upd_date = date.fromisoformat(upd_str)
            if oldest_update is None or upd_str < oldest_update:
                oldest_update = upd_str
            if (today - upd_date).days > threshold_days:
                stale_funds.append(row["scheme_name"])
        except ValueError:
            stale_funds.append(row["scheme_name"])

    slot_5_pending = False
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            slot_5_pending = "pending" in str(report.get("fund_5_status", "")).lower()
        except Exception:
            slot_5_pending = False

    stale_warning = None
    if stale_funds:
        stale_warning = (
            f"Freshness notice: Data for {', '.join(stale_funds)} is older than "
            f"{threshold_days} days (oldest refresh: {oldest_update or NOT_AVAILABLE})."
        )

    return {
        "is_stale": bool(stale_funds),
        "stale_warning": stale_warning,
        "oldest_refresh_date": oldest_update,
        "slot_5_pending": slot_5_pending,
    }


def validate_answer_post_llm(
    generation_result: dict[str, Any],
    retrieval_result: dict[str, Any],
    *,
    reference_date: date | None = None,
    report_path: Path = VALIDATION_REPORT_PATH,
) -> dict[str, Any]:
    """Verify LLM output against CSV truth, attribution rules, and neutral policy."""
    records = retrieval_result.get("records") or []
    sources = retrieval_result.get("sources") or []
    summary = (generation_result.get("summary") or "").strip()

    if retrieval_result.get("status") != "ok" or not records:
        return {
            **generation_result,
            "guardrail_passed": True,
            "guardrail_flags": [],
            "freshness": {"is_stale": False, "stale_warning": None, "slot_5_pending": True},
        }

    flags: list[str] = []
    allowed_numbers = _collect_verified_numeric_tokens(records)

    # 1. Check advisory/predictive leakage
    for pattern in _POST_ADVISORY_PATTERNS:
        if pattern.search(summary):
            flags.append("advisory_phrasing_replaced")
            break

    # 2. Check zero-coercion for known Not Available fields
    has_missing_lumpsum = any(r.get("min_lumpsum_inr") == NOT_AVAILABLE for r in records)
    has_missing_5y = any(r.get("return_5y_pct") == NOT_AVAILABLE for r in records)
    if has_missing_lumpsum and _ZERO_COERCE_LUMPSUM_RE.search(summary):
        flags.append("zero_coercion_lumpsum")
    if has_missing_5y and _ZERO_COERCE_5Y_RE.search(summary):
        flags.append("zero_coercion_5y_return")

    # 3. Verify every % and INR figure mentioned in summary exists in CSV records
    for pct_str in _PCT_IN_TEXT_RE.findall(summary):
        if round(float(pct_str), 4) not in allowed_numbers:
            flags.append(f"unverified_percentage:{pct_str}%")
            break

    for inr_str in _INR_IN_TEXT_RE.findall(summary):
        if round(float(inr_str.replace(",", "")), 4) not in allowed_numbers:
            flags.append(f"unverified_inr:{inr_str}")
            break

    if not summary:
        flags.append("empty_summary")

    # Replace summary with deterministic CSV-grounded fallback if any check failed
    if flags:
        summary = _build_deterministic_fallback_summary(
            retrieval_result,
            "Post-retrieval verification enforced verified dataset summary",
        )

    # 4. Ensure source URLs and as-of dates are present
    missing_urls = [s["source_url"] for s in sources if s["source_url"] not in summary]
    if missing_urls:
        attr_lines = ["", "Verified Sources & As-of Dates:"]
        for s in sources:
            attr_lines.append(
                f"- {s['scheme_name']}: {s['source_url']} "
                f"(NAV/Returns as of {s['nav_date']}, ER as of {s['expense_ratio_as_of_date']}, "
                f"Portfolio as of {s['portfolio_as_of_date']})"
            )
        summary = f"{summary.rstrip()}\n" + "\n".join(attr_lines)

    if DISCLAIMER_TEXT.lower() not in summary.lower():
        summary = f"{summary.rstrip()}\n\n{DISCLAIMER_TEXT}"

    freshness = _check_freshness(
        records,
        reference_date=reference_date,
        report_path=report_path,
    )

    return {
        **generation_result,
        "summary": summary,
        "sources": sources,
        "is_live_ai": bool(generation_result.get("is_live_ai")) and len(flags) == 0,
        "guardrail_passed": len(flags) == 0,
        "guardrail_flags": flags,
        "freshness": freshness,
    }


def run_guarded_comparison(
    query: str,
    *,
    selected_fund_ids: list[str] | None = None,
    groq_client: Any | None = None,
    csv_path: Path = CLEANED_CSV_PATH,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Execute Pre-Retrieval Guardrails -> Phase 4 Retrieval -> Phase 5 Groq -> Post-LLM Guardrails."""
    pre_check = validate_query_pre_retrieval(query, selected_fund_ids=selected_fund_ids)
    if not pre_check["allowed"]:
        return {
            "status": "blocked_guardrail",
            "reason": pre_check["reason"],
            "summary": pre_check["message"],
            "records": [],
            "sources": [],
            "guardrail_passed": False,
            "guardrail_flags": [pre_check["reason"]],
            "freshness": {"is_stale": False, "stale_warning": None, "slot_5_pending": True},
        }

    retrieval = retrieve_for_comparison(
        query,
        selected_fund_ids=selected_fund_ids,
        csv_path=csv_path,
    )
    generation = generate_comparison_summary(
        query,
        retrieval,
        groq_client=groq_client,
    )
    validated = validate_answer_post_llm(
        generation,
        retrieval,
        reference_date=reference_date,
    )
    return {
        **validated,
        "retrieval_status": retrieval["status"],
        "requested_fields": retrieval.get("requested_fields") or [],
    }
