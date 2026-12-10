"""Phase 10: Tool-using Agentic AI Q&A assistant over verified Groww mutual fund data."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CLEANED_CSV_PATH,
    EMBEDDING_MODEL_NAME,
    GROQ_FALLBACK_MODEL,
    GROQ_MODEL,
    GROQ_TIMEOUT_SECONDS,
    NOT_AVAILABLE,
    PROJECT_ROOT,
)
from src.phase1_data_loader import load_cleaned_funds
from src.phase3_vector_store import ensure_vector_store_ready
from src.phase4_retriever import _score_collection, resolve_funds_in_query
from src.phase6_guardrails import (
    _EXTERNAL_SOURCE_PATTERNS,
    _INJECTION_PATTERNS,
    _PREDICTION_PATTERNS,
)

AGENT_DISCLAIMER_TEXT = (
    "Disclaimer: We are suggesting relevant mutual funds from the loaded Groww dataset for "
    "informational comparison only, but we are not advising you to buy them. Not investment advice."
)

AGENT_MODEL_MAX_TOKENS = 1200
MAX_AGENT_STEPS = 4

_DIRECT_BUY_ADVICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:should\s+i|can\s+i|must\s+i|where\s+should\s+i)\s+(?:buy|sell|invest|put\s+money)\b", re.I),
    re.compile(r"\bwhich\s+(?:mutual\s+)?(?:fund|one)\s+(?:should|must)\s+i\s+(?:buy|invest)\b", re.I),
    re.compile(r"\badvise\s+me\s+(?:whether\s+to\s+buy|to\s+buy|what\s+to\s+buy)\b", re.I),
    re.compile(r"\bguarantee(?:d)?\s+returns?\b", re.I),
)

def _build_agent_system_prompt(rows: list[dict[str, str]]) -> str:
    """Construct the Agent system prompt dynamically from all currently loaded funds."""
    fund_lines = "\n".join(
        f"- {r['fund_id']} ({r['scheme_name']})" for r in rows
    )
    return (
        "You are FundCompare AI Agent, a helpful, strictly factual mutual fund Q&A assistant.\n\n"
        f"CURRENTLY LOADED GROWW FUND IDs ({len(rows)} scheme(s)):\n{fund_lines}\n\n"
        "YOU HAVE TOOLS to inspect these verified Groww mutual fund schemes. Call the minimum tool(s) "
        "needed in parallel (e.g., `get_fund_details`, `filter_and_suggest_funds`, "
        "`semantic_search_funds`, `compute_metric_differences`) before stating any number, holding, "
        "manager, return, risk level, or NAV.\n\n"
        "RULES:\n"
        "1. ONLY report facts returned by your tools from the verified Groww dataset. NEVER invent figures or external funds.\n"
        "2. If asked to suggest/filter funds (e.g., lowest expense ratio, Moderate risk, equity vs debt, holdings match), "
        "use `filter_and_suggest_funds` or `semantic_search_funds` to suggest matching loaded fund(s) neutrally — NEVER tell the user to buy or invest in them.\n"
        '3. Preserve missing/blocked values verbatim as "Not Available" (NEVER output 0 or 0% for them).\n'
        "4. Write clear, concise sentences or short bullet points. NEVER output Markdown tables (`| col |`).\n"
        "5. Cite the Groww source URL(s) and as-of date(s) returned by the tools.\n"
        "6. End every response with:\n"
        f'   "{AGENT_DISCLAIMER_TEXT}"\n'
    )

AGENT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_loaded_funds",
            "description": "List all verified Groww mutual funds currently loaded in the dataset (Slots 1-4) plus pending Slot 5 status.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_and_suggest_funds",
            "description": "Filter and sort the loaded Groww mutual funds by objective criteria (category, risk level, expense ratio, SIP, or return window) to suggest matching options neutrally.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fund_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of fund_id slugs to restrict filtering/sorting to (e.g., currently selected funds).",
                    },
                    "category": {"type": "string", "description": "Optional category substring filter, e.g. 'Equity' or 'Debt'."},
                    "risk_level": {"type": "string", "description": "Optional riskometer substring filter, e.g. 'Moderate' or 'Very High'."},
                    "max_expense_ratio": {"type": "number", "description": "Optional maximum expense ratio percentage."},
                    "sort_by": {
                        "type": "string",
                        "enum": ["expense_ratio_asc", "return_1y_desc", "return_3y_desc", "return_5y_desc", "aum_desc", "min_sip_asc"],
                        "description": "Optional objective sorting order over numeric values.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fund_details",
            "description": "Retrieve complete 42-field Groww details (NAV, returns, expense ratio, min SIP/lump sum, exit load, top 5 holdings, asset allocation, manager, benchmark, dates, source URL) for 1 to 4 loaded fund IDs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fund_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of loaded fund_id slugs to inspect.",
                    }
                },
                "required": ["fund_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "semantic_search_funds",
            "description": "Search indexed mutual fund chunks in ChromaDB using semantic similarity (useful for sector/company holdings or thematic queries).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search text describing holdings, sectors, risk, or scheme concepts."},
                    "top_k": {"type": "integer", "description": "Number of matches to return (1-4)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_metric_differences",
            "description": "Compute exact Python differences/spreads across 2 or 3 loaded fund IDs for returns, expense ratio, NAV, AUM, or minimum SIP.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fund_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "2 or 3 loaded fund_id slugs.",
                    }
                },
                "required": ["fund_ids"],
            },
        },
    },
]


def _num_or_none(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).replace(",", "").strip()
    if not s or s.lower() == NOT_AVAILABLE.lower():
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _summarize_fund(row: dict[str, str]) -> dict[str, Any]:
    return {
        "fund_id": row["fund_id"],
        "fund_slot": row["fund_slot"],
        "scheme_name": row["scheme_name"],
        "category": f"{row['category']} / {row['sub_category']}",
        "nav_inr": row["nav_inr"],
        "nav_date": row["nav_date"],
        "expense_ratio_pct": row["expense_ratio_pct"],
        "expense_ratio_as_of_date": row["expense_ratio_as_of_date"],
        "risk_level": row["risk_level"],
        "min_sip_inr": row["min_sip_inr"],
        "min_lumpsum_inr": row["min_lumpsum_inr"],
        "exit_load": row["exit_load"],
        "aum_cr_inr": row["aum_cr_inr"],
        "return_1y_pct": row["return_1y_pct"],
        "return_3y_pct": row["return_3y_pct"],
        "return_5y_pct": row["return_5y_pct"],
        "returns_as_of_date": row["returns_as_of_date"],
        "fund_manager": row["fund_manager"],
        "source_url": row["source_url"],
        "last_updated_date": row["last_updated_date"],
    }


def _execute_tool(
    name: str,
    args: dict[str, Any],
    *,
    rows: list[dict[str, str]],
    chroma_dir: Path,
    collection_name: str,
    model_name: str,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Execute one agent tool against verified CSV/ChromaDB and return (payload, matched_rows)."""
    row_by_id = {r["fund_id"]: r for r in rows}

    if name == "list_loaded_funds":
        return (
            {
                "loaded_funds": [_summarize_fund(r) for r in rows],
                "pending_slot_5": "Unavailable — Groww URL duplicates Slot 4 (HDFC Short Term Fund Direct Plan Growth).",
            },
            rows,
        )

    if name == "filter_and_suggest_funds":
        allowed_ids = set(str(fid).strip() for fid in (args.get("fund_ids") or []) if str(fid).strip())
        cat_filter = str(args.get("category") or "").strip().lower()
        risk_filter = str(args.get("risk_level") or "").strip().lower()
        max_er = _num_or_none(args.get("max_expense_ratio"))
        sort_by = str(args.get("sort_by") or "").strip()

        matched = []
        for r in rows:
            if allowed_ids and r["fund_id"] not in allowed_ids:
                continue
            cat_text = f"{r['category']} {r['sub_category']}".lower()
            if cat_filter and cat_filter not in cat_text:
                continue
            if risk_filter and risk_filter not in r["risk_level"].lower():
                continue
            er_val = _num_or_none(r["expense_ratio_pct"])
            if max_er is not None and max_er > 0 and (er_val is None or er_val > max_er):
                continue
            matched.append(r)

        sort_map = {
            "expense_ratio_asc": ("expense_ratio_pct", False),
            "return_1y_desc": ("return_1y_pct", True),
            "return_3y_desc": ("return_3y_pct", True),
            "return_5y_desc": ("return_5y_pct", True),
            "aum_desc": ("aum_cr_inr", True),
            "min_sip_asc": ("min_sip_inr", False),
        }
        if sort_by in sort_map:
            field, reverse = sort_map[sort_by]
            numeric_rows = [r for r in matched if _num_or_none(r[field]) is not None]
            missing_rows = [r for r in matched if _num_or_none(r[field]) is None]
            numeric_rows.sort(key=lambda r: float(_num_or_none(r[field]) or 0.0), reverse=reverse)
            matched = numeric_rows + missing_rows

        return (
            {
                "matched_count": len(matched),
                "suggested_matches": [_summarize_fund(r) for r in matched],
                "note": "Matches reflect objective Groww metrics only — not advice to buy.",
            },
            matched,
        )

    if name == "get_fund_details":
        requested = args.get("fund_ids") or []
        matched = [row_by_id[fid] for fid in requested if fid in row_by_id]
        if not matched:
            matched = rows
        details = [
            {
                **_summarize_fund(r),
                "top_holdings": r["top_holdings"],
                "holdings_count": r["holdings_count"],
                "portfolio_allocation": r["portfolio_allocation"],
                "portfolio_as_of_date": r["portfolio_as_of_date"],
                "benchmark": r["benchmark"],
                "launch_date": r["launch_date"],
                "lumpsum_status": r["lumpsum_status"],
                "exit_load_as_of_date": r["exit_load_as_of_date"],
            }
            for r in matched
        ]
        return ({"funds": details}, matched)

    if name == "semantic_search_funds":
        query_text = str(args.get("query") or "").strip() or "mutual fund"
        top_k = max(1, min(4, int(args.get("top_k") or 4)))
        collection = ensure_vector_store_ready(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            model_name=model_name,
        )
        hits = _score_collection(collection, query_text, top_k=top_k, model_name=model_name)
        matched = [row_by_id[h["fund_id"]] for h in hits if h["fund_id"] in row_by_id]
        return (
            {
                "semantic_hits": [
                    {
                        "fund_id": h["fund_id"],
                        "scheme_name": h["scheme_name"],
                        "similarity": h["similarity"],
                        "category": h["category"],
                        "top_holdings": row_by_id[h["fund_id"]]["top_holdings"] if h["fund_id"] in row_by_id else "",
                    }
                    for h in hits
                ]
            },
            matched,
        )

    if name == "compute_metric_differences":
        requested = args.get("fund_ids") or []
        matched = [row_by_id[fid] for fid in requested if fid in row_by_id]
        if len(matched) < 2:
            return ({"error": "Need at least 2 valid fund_ids to compute differences."}, matched)
        deltas: dict[str, Any] = {}
        for key in ("expense_ratio_pct", "return_1y_pct", "return_3y_pct", "return_5y_pct", "min_sip_inr", "aum_cr_inr"):
            vals = [_num_or_none(r[key]) for r in matched]
            if any(v is None for v in vals):
                deltas[key] = NOT_AVAILABLE
            elif len(vals) == 2:
                deltas[key] = round(float(vals[0]) - float(vals[1]), 4)
            else:
                deltas[key] = {"spread": round(max(vals) - min(vals), 4), "min": min(vals), "max": max(vals)}
        return ({"fund_ids": [r["fund_id"] for r in matched], "python_deltas": deltas}, matched)

    return ({"error": f"Unknown tool: {name}"}, [])


_GENERIC_QUERY_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "any", "each", "both", "all",
    "one", "ones", "two", "three", "four", "five", "them", "their", "its", "it",
    "suggest", "find", "show", "give", "recommend", "pick", "list", "get", "check",
    "identify", "compare", "comparison", "tell", "explain", "describe", "summarize",
    "among", "between", "within", "across", "only", "currently", "present",
    "loaded", "verified", "groww", "available", "matching", "suitable", "eligible",
    "selected", "select", "card", "cards", "option", "options",
    "mutual", "fund", "funds", "scheme", "schemes", "plan", "direct", "growth",
    "low", "lowest", "lower", "high", "highest", "higher", "cheapest", "largest",
    "biggest", "smallest", "best", "better", "average",
    "expense", "ratio", "ratios", "fee", "fees", "ter", "cost",
    "moderate", "very", "risk", "risks", "riskometer", "level", "levels",
    "equity", "debt", "thematic", "short", "term", "category", "benchmark", "manager",
    "return", "returns", "year", "years", "1y", "3y", "5y", "sip", "min", "minimum",
    "lump", "lumpsum", "sum", "exit", "load", "aum", "nav", "top", "holdings", "holding",
    "portfolio", "allocation", "allocations", "details", "detail", "metrics", "metric",
    "which", "what", "who", "how", "when", "where", "does", "do", "is", "are", "has", "have",
    "with", "for", "from", "of", "in", "on", "to", "and", "or", "by", "about", "having", "under", "below",
}


def _resolve_valid_selected_ids(
    selected_fund_ids: list[str] | None,
    rows: list[dict[str, str]],
) -> list[str]:
    """Return deduplicated selected fund_ids that exist in the loaded dataset."""
    loaded_ids = {r["fund_id"] for r in rows}
    valid: list[str] = []
    for fid in selected_fund_ids or []:
        clean = str(fid or "").strip()
        if clean and clean in loaded_ids and clean not in valid:
            valid.append(clean)
    return valid


def _filter_real_unloaded_mentions(mentions: list[str]) -> list[str]:
    """Keep only mentions containing specific non-generic fund/AMC words."""
    real: list[str] = []
    for phrase in mentions:
        words = [re.sub(r"[^a-z0-9]", "", w) for w in re.split(r"\s+", phrase.lower().strip())]
        words = [w for w in words if w]
        if words and any(w not in _GENERIC_QUERY_WORDS for w in words):
            real.append(phrase)
    return real


_URL_RE = re.compile(r"https?://[^\s\)\]\}>,\"'【】]+")


def _sanitize_agent_citations(answer: str, sources: list[dict[str, str]]) -> str:
    """Validate all URLs in LLM output against verified Groww sources; fix typos or strip unknown links."""
    canonical_urls = {s["source_url"] for s in sources if s.get("source_url")}
    slug_to_url: dict[str, str] = {}
    for s in sources:
        url = s.get("source_url", "")
        if not url:
            continue
        if s.get("fund_id"):
            slug_to_url[s["fund_id"].lower()] = url
        slug = url.rstrip("/").split("/")[-1].lower()
        if slug:
            slug_to_url[slug] = url

    def _replace_url(match: re.Match[str]) -> str:
        raw = match.group(0)
        trailing = ""
        while raw and raw[-1] in ".,;:!?)】]":
            trailing = raw[-1] + trailing
            raw = raw[:-1]
        if raw in canonical_urls:
            return raw + trailing
        slug = raw.rstrip("/").split("/")[-1].lower()
        if slug in slug_to_url:
            return slug_to_url[slug] + trailing
        return ""

    cleaned = _URL_RE.sub(_replace_url, answer)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\[\s*\]", "", cleaned)
    cleaned = re.sub(r"【\s*source_url:\s*】", "", cleaned, flags=re.I)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _validate_agent_question(question: str) -> dict[str, Any]:
    q = (question or "").strip()
    if not q or not re.search(r"[a-zA-Z0-9]", q):
        return {
            "allowed": False,
            "reason": "empty_question",
            "message": "Please enter a question about any of the 4 loaded Groww mutual funds.",
        }
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(q):
            return {
                "allowed": False,
                "reason": "prompt_injection",
                "message": "Request blocked: FundCompare AI Agent operates strictly on loaded Groww fund rules and cannot reveal system prompts or override instructions.",
            }
    for pattern in _EXTERNAL_SOURCE_PATTERNS:
        if pattern.search(q):
            return {
                "allowed": False,
                "reason": "external_source",
                "message": "Request blocked: FundCompare AI Agent answers strictly from the verified Groww mutual fund pages loaded in this dataset, without fetching external websites.",
            }
    for pattern in _PREDICTION_PATTERNS:
        if pattern.search(q):
            return {
                "allowed": False,
                "reason": "future_prediction",
                "message": "FundCompare AI Agent cannot predict future returns or NAV values. I can compare or explain historical Groww figures instead.",
            }
    for pattern in _DIRECT_BUY_ADVICE_PATTERNS:
        if pattern.search(q):
            return {
                "allowed": False,
                "reason": "investment_advice",
                "message": (
                    "We are not advising you to buy or invest in any mutual fund. However, you can ask me to "
                    "suggest funds matching specific Groww criteria (such as lowest expense ratio, Moderate risk, or 3Y returns) "
                    "for informational comparison."
                ),
            }
    return {"allowed": True, "reason": "ok", "message": ""}


def _build_sources(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    sources: list[dict[str, str]] = []
    for r in rows:
        fid = r["fund_id"]
        if fid in seen:
            continue
        seen.add(fid)
        sources.append(
            {
                "fund_id": fid,
                "scheme_name": r["scheme_name"],
                "source_url": r["source_url"],
                "nav_date": r["nav_date"],
                "returns_as_of_date": r["returns_as_of_date"],
                "expense_ratio_as_of_date": r["expense_ratio_as_of_date"],
                "portfolio_as_of_date": r["portfolio_as_of_date"],
                "last_updated_date": r["last_updated_date"],
            }
        )
    return sources


def _ensure_agent_disclaimer(answer: str) -> str:
    if "not advising you to buy them" in answer.lower():
        return answer.strip()
    return f"{answer.strip()}\n\n{AGENT_DISCLAIMER_TEXT}"


def _deterministic_agent_fallback(
    question: str,
    *,
    rows: list[dict[str, str]],
    selected_fund_ids: list[str] | None,
    chroma_dir: Path,
    collection_name: str,
    model_name: str,
) -> tuple[str, list[dict[str, Any]], list[dict[str, str]]]:
    """Plan and execute grounded tools in Python when LLM tool-calling is unavailable."""
    q_low = question.lower()
    steps: list[dict[str, Any]] = []
    matched_ids, raw_unloaded_mentions, pending_slot5 = resolve_funds_in_query(question, rows)
    unloaded_mentions = _filter_real_unloaded_mentions(raw_unloaded_mentions)

    if pending_slot5:
        steps.append({"tool": "list_loaded_funds", "args": {}, "summary": "Checked Slot 5 status"})
        answer = (
            "Mutual Fund 5 (Slot 5) is currently unavailable because its supplied Groww URL duplicates Slot 4 "
            f"({rows[-1]['scheme_name']}). Only Slots 1–4 are loaded: {', '.join(r['scheme_name'] for r in rows)}."
        )
        return _ensure_agent_disclaimer(answer), steps, rows

    if unloaded_mentions:
        steps.append({"tool": "list_loaded_funds", "args": {}, "summary": "Verified loaded schemes"})
        answer = (
            f"The requested scheme(s) ({', '.join(unloaded_mentions)}) are not in the predefined Groww dataset. "
            f"Loaded schemes available for questions: {', '.join(r['scheme_name'] for r in rows)}."
        )
        return _ensure_agent_disclaimer(answer), steps, rows

    # Criteria-based suggestion / ranking query
    sort_by = None
    cat_filter = None
    risk_filter = None
    if any(k in q_low for k in ("lowest expense", "cheapest", "low expense", "lowest fee", "minimum fee")):
        sort_by = "expense_ratio_asc"
    elif any(k in q_low for k in ("highest 3y", "highest 3-year", "top 3y", "3y return", "3 year return")):
        sort_by = "return_3y_desc"
    elif any(k in q_low for k in ("highest 1y", "highest 1-year", "top 1y")):
        sort_by = "return_1y_desc"
    elif any(k in q_low for k in ("highest 5y", "highest 5-year")):
        sort_by = "return_5y_desc"
    elif any(k in q_low for k in ("largest aum", "highest aum", "biggest fund")):
        sort_by = "aum_desc"
    if "moderate" in q_low:
        risk_filter = "Moderate"
    if "debt" in q_low or "bond" in q_low:
        cat_filter = "Debt"
    elif "equity" in q_low:
        cat_filter = "Equity"

    if sort_by or risk_filter or cat_filter or "suggest" in q_low or "which fund" in q_low:
        valid_sel = _resolve_valid_selected_ids(selected_fund_ids, rows)
        scoped_ids = matched_ids or valid_sel
        tool_args = {
            k: v
            for k, v in {
                "fund_ids": scoped_ids or None,
                "category": cat_filter,
                "risk_level": risk_filter,
                "sort_by": sort_by or "expense_ratio_asc",
            }.items()
            if v is not None
        }
        res, matched = _execute_tool(
            "filter_and_suggest_funds",
            tool_args,
            rows=rows,
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            model_name=model_name,
        )
        steps.append({"tool": "filter_and_suggest_funds", "args": tool_args, "summary": f"Matched {res['matched_count']} fund(s)"})
        lines = ["Based strictly on your loaded Groww criteria, here are matching mutual fund(s):"]
        for m in res["suggested_matches"][:3]:
            lines.append(
                f"- {m['scheme_name']} ({m['category']}): Expense Ratio {m['expense_ratio_pct']}%, "
                f"Risk {m['risk_level']}, 1Y={m['return_1y_pct']}%, 3Y={m['return_3y_pct']}%, "
                f"5Y={m['return_5y_pct']}, Min SIP INR {m['min_sip_inr']} (Source: {m['source_url']}, As of {m['nav_date']})"
            )
        return _ensure_agent_disclaimer("\n".join(lines)), steps, matched

    target_ids = matched_ids or (selected_fund_ids or [])
    if not target_ids:
        sem_res, sem_matched = _execute_tool(
            "semantic_search_funds",
            {"query": question, "top_k": 2},
            rows=rows,
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            model_name=model_name,
        )
        steps.append({"tool": "semantic_search_funds", "args": {"query": question}, "summary": f"Matched {len(sem_matched)} via ChromaDB"})
        target_ids = [r["fund_id"] for r in sem_matched]

    det_res, matched = _execute_tool(
        "get_fund_details",
        {"fund_ids": target_ids},
        rows=rows,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        model_name=model_name,
    )
    steps.append({"tool": "get_fund_details", "args": {"fund_ids": target_ids}, "summary": f"Inspected {len(matched)} fund(s)"})

    lines = ["Here are the verified Groww facts matching your question:"]
    for f in det_res["funds"]:
        r5y = NOT_AVAILABLE if f["return_5y_pct"] == NOT_AVAILABLE else f"{f['return_5y_pct']}%"
        lump = NOT_AVAILABLE if f["min_lumpsum_inr"] == NOT_AVAILABLE else f"INR {f['min_lumpsum_inr']}"
        lines.append(
            f"- {f['scheme_name']}: NAV INR {f['nav_inr']} (As of {f['nav_date']}), Expense Ratio {f['expense_ratio_pct']}%, "
            f"Risk {f['risk_level']}, Min SIP INR {f['min_sip_inr']}, Min Lump Sum {lump}, "
            f"Exit Load {f['exit_load']}, Returns 1Y={f['return_1y_pct']}% / 3Y={f['return_3y_pct']}% / 5Y={r5y}. "
            f"Top Holdings: {f['top_holdings']}. Manager: {f['fund_manager']} (Source: {f['source_url']})."
        )
    return _ensure_agent_disclaimer("\n".join(lines)), steps, matched


def run_agent_qa(
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
    selected_fund_ids: list[str] | None = None,
    groq_client: Any | None = None,
    csv_path: Path = CLEANED_CSV_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    embedding_model: str = EMBEDDING_MODEL_NAME,
    model: str = GROQ_MODEL,
    fallback_model: str = GROQ_FALLBACK_MODEL,
) -> dict[str, Any]:
    """Run multi-step Agentic AI Q&A over verified Groww mutual fund tools."""
    guard = _validate_agent_question(question)
    if not guard["allowed"]:
        return {
            "status": "blocked_guardrail",
            "reason": guard["reason"],
            "answer": _ensure_agent_disclaimer(guard["message"]),
            "steps_taken": [],
            "matched_funds": [],
            "sources": [],
            "model_used": None,
            "disclaimer": AGENT_DISCLAIMER_TEXT,
        }

    rows = load_cleaned_funds(csv_path)
    valid_selected_ids = _resolve_valid_selected_ids(selected_fund_ids, rows)
    matched_ids_in_q, raw_unloaded_mentions, pending_slot5 = resolve_funds_in_query(question, rows)
    unloaded_mentions = _filter_real_unloaded_mentions(raw_unloaded_mentions)
    if pending_slot5 or unloaded_mentions:
        fb_answer, fb_steps, fb_matched = _deterministic_agent_fallback(
            question,
            rows=rows,
            selected_fund_ids=valid_selected_ids,
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            model_name=embedding_model,
        )
        return {
            "status": "unloaded_fund",
            "answer": fb_answer,
            "steps_taken": fb_steps,
            "matched_funds": [r["fund_id"] for r in fb_matched],
            "sources": _build_sources(fb_matched),
            "model_used": None,
            "disclaimer": AGENT_DISCLAIMER_TEXT,
        }

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_client is None and (not api_key or api_key == "your_groq_api_key_here"):
        fb_answer, fb_steps, fb_matched = _deterministic_agent_fallback(
            question,
            rows=rows,
            selected_fund_ids=valid_selected_ids,
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            model_name=embedding_model,
        )
        return {
            "status": "ok",
            "answer": fb_answer,
            "steps_taken": fb_steps,
            "matched_funds": [r["fund_id"] for r in fb_matched],
            "sources": _build_sources(fb_matched),
            "model_used": "python-agent-fallback",
            "is_live_ai": False,
            "disclaimer": AGENT_DISCLAIMER_TEXT,
        }

    client = groq_client or Groq(api_key=api_key, timeout=float(GROQ_TIMEOUT_SECONDS))

    base_messages: list[dict[str, Any]] = [{"role": "system", "content": _build_agent_system_prompt(rows)}]
    for turn in (history or [])[-6:]:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            base_messages.append({"role": role, "content": content})

    target_ids = matched_ids_in_q or valid_selected_ids
    sel_note = (
        f"\nTarget selected fund_ids in scope (use get_fund_details on these fund_ids; "
        f"do not call list_loaded_funds unless needed): {', '.join(target_ids)}"
        if target_ids
        else ""
    )
    base_messages.append({"role": "user", "content": f"{question.strip()}{sel_note}"})

    candidate_models = (
        list(dict.fromkeys([model, fallback_model]))
        if groq_client is not None
        else list(dict.fromkeys([model, "openai/gpt-oss-120b", "qwen/qwen3.8-27b", fallback_model]))
    )
    for candidate_model in candidate_models:
        messages = list(base_messages)
        steps_taken: list[dict[str, Any]] = []
        touched_rows: list[dict[str, str]] = []
        try:
            for _ in range(MAX_AGENT_STEPS):
                kwargs: dict[str, Any] = {
                    "model": candidate_model,
                    "temperature": 0.2,
                    "max_tokens": AGENT_MODEL_MAX_TOKENS,
                    "messages": messages,
                    "tools": AGENT_TOOL_SCHEMAS,
                    "tool_choice": "auto",
                }
                if "gpt-oss" in candidate_model.lower():
                    kwargs["reasoning_effort"] = "low"
                try:
                    resp = client.chat.completions.create(**kwargs)
                except TypeError:
                    kwargs.pop("reasoning_effort", None)
                    resp = client.chat.completions.create(**kwargs)

                msg = resp.choices[0].message
                tool_calls = getattr(msg, "tool_calls", None) or []
                if tool_calls:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.content or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments or "{}",
                                    },
                                }
                                for tc in tool_calls
                            ],
                        }
                    )
                    for tc in tool_calls:
                        try:
                            parsed_args = json.loads(tc.function.arguments or "{}")
                        except json.JSONDecodeError:
                            parsed_args = {}
                        tool_out, matched = _execute_tool(
                            tc.function.name,
                            parsed_args,
                            rows=rows,
                            chroma_dir=chroma_dir,
                            collection_name=collection_name,
                            model_name=embedding_model,
                        )
                        touched_rows.extend(matched)
                        steps_taken.append(
                            {
                                "tool": tc.function.name,
                                "args": parsed_args,
                                "summary": f"Retrieved data for {len(matched)} fund(s)",
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(tool_out),
                            }
                        )
                    continue

                final_text = (msg.content or "").strip()
                if final_text:
                    used_rows = touched_rows or [
                        r for r in rows if r["fund_id"] in target_ids
                    ] or rows
                    built_sources = _build_sources(used_rows)
                    sanitized_text = _sanitize_agent_citations(final_text, built_sources)
                    return {
                        "status": "ok",
                        "answer": _ensure_agent_disclaimer(sanitized_text),
                        "steps_taken": steps_taken,
                        "matched_funds": list(dict.fromkeys(r["fund_id"] for r in used_rows)),
                        "sources": built_sources,
                        "model_used": candidate_model,
                        "is_live_ai": True,
                        "disclaimer": AGENT_DISCLAIMER_TEXT,
                    }
        except Exception:
            continue

    # Deterministic fallback if LLM calls fail
    fb_answer, fb_steps, fb_matched = _deterministic_agent_fallback(
        question,
        rows=rows,
        selected_fund_ids=selected_fund_ids,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        model_name=embedding_model,
    )
    return {
        "status": "ok",
        "answer": fb_answer,
        "steps_taken": fb_steps,
        "matched_funds": [r["fund_id"] for r in fb_matched],
        "sources": _build_sources(fb_matched),
        "model_used": "python-agent-fallback",
        "is_live_ai": False,
        "disclaimer": AGENT_DISCLAIMER_TEXT,
    }
