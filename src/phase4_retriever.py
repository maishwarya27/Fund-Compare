"""Phase 4: Metadata-filtered hybrid retrieval (Resolver + ChromaDB + CSV truth lookup)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CLEANED_CSV_PATH,
    EMBEDDING_MODEL_NAME,
)
from src.phase1_data_loader import load_cleaned_funds
from src.phase3_vector_store import embed_texts, ensure_vector_store_ready

_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
_SPACE_RE = re.compile(r"\s+")
_PENDING_SLOT_RE = re.compile(r"\b(?:mutual\s+fund|fund|slot)\s*5\b", re.I)
_GENERIC_FUND_PHRASE_RE = re.compile(
    r"\b(?:[a-z0-9]+\s+){0,4}?(?:fund|funds|scheme|plan)\b", re.I
)

_IGNORED_GENERIC_PHRASES = {
    "fund",
    "funds",
    "mutual fund",
    "mutual funds",
    "scheme",
    "plan",
    "direct plan",
    "loaded fund",
    "loaded funds",
    "unloaded fund",
    "these funds",
    "those funds",
    "both funds",
    "all funds",
    "each fund",
    "which fund",
    "the fund",
    "a fund",
    "any fund",
    "2 funds",
    "3 funds",
    "4 funds",
    "5 funds",
    "two funds",
    "three funds",
    "four funds",
    "five funds",
    "debt fund",
    "equity fund",
    "short term fund",
}

_EXTRA_SHORT_ALIASES: dict[str, list[str]] = {
    "hdfc-defence-fund-direct-growth": ["hdfc defence", "defence fund"],
    "hdfc-equity-fund-direct-growth": [
        "hdfc equity",
        "hdfc flexi cap",
        "flexi cap fund",
        "hdfc flexi",
    ],
    "hdfc-mid-cap-fund-direct-growth": [
        "hdfc mid cap",
        "hdfc midcap",
        "mid cap fund",
        "midcap fund",
    ],
    "hdfc-short-term-fund-direct-plan-growth": [
        "hdfc short term",
        "short term fund",
        "hdfc short term debt",
    ],
}

FIELD_KEYWORDS: dict[str, tuple[str, ...]] = {
    "returns": ("return", "returns", "1m", "3m", "6m", "1y", "3y", "5y", "cagr", "performance"),
    "expense_ratio": ("expense", "expense ratio", "ter", "fee", "fees", "charges"),
    "risk": ("risk", "riskometer", "volatility"),
    "min_sip": ("sip", "minimum sip", "min sip"),
    "min_lumpsum": ("lump sum", "lumpsum", "one time", "minimum investment"),
    "exit_load": ("exit load", "redemption", "stamp duty"),
    "top_holdings": ("holding", "holdings", "stocks", "portfolio", "companies"),
    "portfolio_allocation": ("allocation", "sector", "sectors", "asset split", "equity debt"),
    "nav_aum": ("nav", "aum", "fund size", "size"),
    "manager_benchmark": ("manager", "managers", "benchmark", "index"),
}

DEFAULT_COMPARISON_FIELDS: list[str] = [
    "returns",
    "expense_ratio",
    "risk",
    "min_sip",
    "min_lumpsum",
    "exit_load",
    "top_holdings",
]


def normalize_text(text: str) -> str:
    """Lowercase and collapse punctuation/hyphens into single spaces."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def _build_alias_pairs(rows: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Return (normalized_alias, fund_id) sorted longest-first for greedy matching."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for row in rows:
        fid = row["fund_id"]
        raw_aliases = [
            row.get("scheme_name", ""),
            row.get("fund_name", ""),
            fid.replace("-", " "),
            *row.get("aliases", "").split("|"),
            *_EXTRA_SHORT_ALIASES.get(fid, []),
        ]
        for alias in raw_aliases:
            norm = normalize_text(alias)
            if norm and (norm, fid) not in seen:
                seen.add((norm, fid))
                pairs.append((norm, fid))

    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def extract_requested_fields(query: str) -> list[str]:
    """Identify which comparison attributes the user asked about."""
    norm = normalize_text(query)
    matched: list[str] = []
    for field, keywords in FIELD_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", norm) for kw in keywords):
            matched.append(field)
    return matched if matched else list(DEFAULT_COMPARISON_FIELDS)


def resolve_funds_in_query(
    query: str,
    rows: list[dict[str, str]],
) -> tuple[list[str], list[str], bool]:
    """Match loaded fund IDs in order of appearance and flag unloaded fund mentions."""
    norm_query = normalize_text(query)
    if not norm_query:
        return [], [], False

    alias_pairs = _build_alias_pairs(rows)
    matches_with_pos: list[tuple[int, str]] = []
    masked_query = norm_query

    for alias, fid in alias_pairs:
        pattern = re.compile(rf"\b{re.escape(alias)}\b")
        for m in pattern.finditer(masked_query):
            matches_with_pos.append((m.start(), fid))
        masked_query = pattern.sub(" __MATCHED_FUND__ ", masked_query)

    matches_with_pos.sort(key=lambda item: item[0])
    ordered_unique_ids: list[str] = []
    for _, fid in matches_with_pos:
        if fid not in ordered_unique_ids:
            ordered_unique_ids.append(fid)

    pending_slot5 = bool(_PENDING_SLOT_RE.search(masked_query))
    unloaded_mentions: list[str] = []

    for m in _GENERIC_FUND_PHRASE_RE.finditer(masked_query):
        phrase = m.group(0).strip()
        if "__matched_fund__" in phrase.lower():
            continue
        norm_phrase = normalize_text(phrase)
        # Strip leading comparison verbs/prepositions from captured phrase
        norm_phrase = re.sub(
            r"^(?:compare|between|with|and|vs|versus|or|show|for|of|in|on|about|tell me about)\s+",
            "",
            norm_phrase,
        ).strip()
        if not norm_phrase or norm_phrase in _IGNORED_GENERIC_PHRASES:
            continue
        if norm_phrase not in unloaded_mentions:
            unloaded_mentions.append(norm_phrase)

    return ordered_unique_ids, unloaded_mentions, pending_slot5


def _build_where_filter(
    fund_ids: list[str],
    category_filter: str | None = None,
    sub_category_filter: str | None = None,
    data_date_filter: str | None = None,
) -> dict[str, Any]:
    """Construct a ChromaDB metadata where filter using fund_id and optional facts."""
    clauses: list[dict[str, Any]] = []
    if len(fund_ids) == 1:
        clauses.append({"fund_id": fund_ids[0]})
    else:
        clauses.append({"fund_id": {"$in": fund_ids}})

    if category_filter:
        clauses.append({"category": category_filter})
    if sub_category_filter:
        clauses.append({"sub_category": sub_category_filter})
    if data_date_filter:
        clauses.append({"data_date": data_date_filter})

    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _score_collection(
    collection: Any,
    query_text: str,
    *,
    where_filter: dict[str, Any] | None = None,
    top_k: int = 5,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> list[dict[str, Any]]:
    """Run vector similarity search and return up to top_k ranked results."""
    total = collection.count()
    if total == 0:
        return []
    n_results = min(top_k, total)
    query_vec = embed_texts([query_text], model_name=model_name)[0]

    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_vec],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where_filter:
        query_kwargs["where"] = where_filter

    raw = collection.query(**query_kwargs)
    hits: list[dict[str, Any]] = []
    for doc_id, doc, meta, dist in zip(
        raw.get("ids", [[]])[0],
        raw.get("documents", [[]])[0],
        raw.get("metadatas", [[]])[0],
        raw.get("distances", [[]])[0],
    ):
        d_val = round(float(dist), 4)
        hits.append(
            {
                "fund_id": doc_id,
                "scheme_name": meta.get("scheme_name", doc_id),
                "category": meta.get("category", ""),
                "sub_category": meta.get("sub_category", ""),
                "data_date": meta.get("data_date", ""),
                "similarity": round(1.0 - d_val, 4),
                "distance": d_val,
                "metadata": meta,
                "document": doc,
            }
        )
    return hits


def retrieve_for_comparison(
    query: str,
    *,
    selected_fund_ids: list[str] | None = None,
    category_filter: str | None = None,
    sub_category_filter: str | None = None,
    data_date_filter: str | None = None,
    top_k: int = 5,
    csv_path: Path = CLEANED_CSV_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> dict[str, Any]:
    """Execute Phase 4 metadata-filtered hybrid retrieval without LLM calls."""
    rows = load_cleaned_funds(csv_path)
    row_by_id = {r["fund_id"]: r for r in rows}
    loaded_names = [r["scheme_name"] for r in rows]

    # Diagnostic top-k similarity across the collection (for observability / top-5 scores)
    top_scores: list[dict[str, Any]] = []
    collection = None
    try:
        collection = ensure_vector_store_ready(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            model_name=model_name,
        )
        if query.strip():
            top_scores = _score_collection(
                collection, query, top_k=top_k, model_name=model_name
            )
    except Exception as exc:
        return {
            "status": "retrieval_error",
            "message": f"Vector database retrieval failed: {exc}",
            "matched_fund_ids": [],
            "requested_fields": [],
            "records": [],
            "vector_hits": [],
            "top_scores": [],
            "sources": [],
        }

    # Resolve fund IDs from UI selection or natural language query
    if selected_fund_ids:
        matched_ids = [fid for fid in dict.fromkeys(selected_fund_ids) if fid in row_by_id]
        unknown_selected = [fid for fid in selected_fund_ids if fid not in row_by_id]
        if unknown_selected:
            return {
                "status": "unloaded_fund",
                "message": (
                    f"Unloaded fund selection: {', '.join(unknown_selected)}. "
                    f"Available loaded funds: {', '.join(loaded_names)}. "
                    "(Slot 5 is currently pending.)"
                ),
                "matched_fund_ids": [],
                "requested_fields": [],
                "records": [],
                "vector_hits": [],
                "top_scores": top_scores,
                "sources": [],
            }
        unloaded_mentions: list[str] = []
        pending_slot5 = False
    else:
        matched_ids, unloaded_mentions, pending_slot5 = resolve_funds_in_query(query, rows)

    if pending_slot5:
        return {
            "status": "unloaded_fund",
            "message": (
                "Mutual Fund 5 (Slot 5) is currently pending/unavailable because its supplied "
                "URL duplicates Mutual Fund 4. Loaded funds available for comparison: "
                f"{', '.join(loaded_names)}."
            ),
            "matched_fund_ids": matched_ids,
            "requested_fields": [],
            "records": [],
            "vector_hits": [],
            "top_scores": top_scores,
            "sources": [],
        }

    if unloaded_mentions:
        return {
            "status": "unloaded_fund",
            "message": (
                f"Fund(s) not found in the predefined Groww dataset: {', '.join(unloaded_mentions)}. "
                f"Only these 4 loaded funds can be compared: {', '.join(loaded_names)}."
            ),
            "matched_fund_ids": matched_ids,
            "requested_fields": [],
            "records": [],
            "vector_hits": [],
            "top_scores": top_scores,
            "sources": [],
        }

    if len(matched_ids) == 0:
        return {
            "status": "no_match",
            "message": (
                "No matching mutual funds found in the loaded Groww dataset. "
                f"Please select or name 2 or 3 of the loaded funds: {', '.join(loaded_names)}. "
                "(Slot 5 is currently pending.)"
            ),
            "matched_fund_ids": [],
            "requested_fields": [],
            "records": [],
            "vector_hits": [],
            "top_scores": top_scores,
            "sources": [],
        }

    if len(matched_ids) == 1:
        only_name = row_by_id[matched_ids[0]]["scheme_name"]
        return {
            "status": "invalid_count",
            "message": (
                f"Only 1 unique loaded fund matched ({only_name}). "
                "Please provide 2 or 3 distinct loaded funds to compare."
            ),
            "matched_fund_ids": matched_ids,
            "requested_fields": [],
            "records": [],
            "vector_hits": [],
            "top_scores": top_scores,
            "sources": [],
        }

    if len(matched_ids) > 3:
        matched_names = [row_by_id[fid]["scheme_name"] for fid in matched_ids]
        return {
            "status": "invalid_count",
            "message": (
                f"Matched {len(matched_ids)} funds ({', '.join(matched_names)}). "
                "Comparisons are limited to 2 or 3 funds per request."
            ),
            "matched_fund_ids": matched_ids,
            "requested_fields": [],
            "records": [],
            "vector_hits": [],
            "top_scores": top_scores,
            "sources": [],
        }

    # Execute metadata-filtered ChromaDB retrieval
    where_filter = _build_where_filter(
        matched_ids,
        category_filter=category_filter,
        sub_category_filter=sub_category_filter,
        data_date_filter=data_date_filter,
    )
    query_for_embed = query.strip() or " ".join(row_by_id[fid]["scheme_name"] for fid in matched_ids)
    filtered_hits = _score_collection(
        collection,
        query_for_embed,
        where_filter=where_filter,
        top_k=len(matched_ids),
        model_name=model_name,
    )

    if not filtered_hits:
        return {
            "status": "no_match",
            "message": (
                "No matching records found in ChromaDB for the requested funds and metadata filters."
            ),
            "matched_fund_ids": matched_ids,
            "requested_fields": extract_requested_fields(query_for_embed),
            "records": [],
            "vector_hits": [],
            "top_scores": top_scores,
            "sources": [],
        }

    # Exact truth lookup from cleaned CSV preserving user's matched order
    hit_ids = {h["fund_id"] for h in filtered_hits}
    ordered_verified_ids = [fid for fid in matched_ids if fid in hit_ids]
    records = [row_by_id[fid] for fid in ordered_verified_ids]
    sources = [
        {
            "fund_id": r["fund_id"],
            "scheme_name": r["scheme_name"],
            "source_url": r["source_url"],
            "nav_date": r["nav_date"],
            "returns_as_of_date": r["returns_as_of_date"],
            "expense_ratio_as_of_date": r["expense_ratio_as_of_date"],
            "portfolio_as_of_date": r["portfolio_as_of_date"],
            "last_updated_date": r["last_updated_date"],
        }
        for r in records
    ]

    return {
        "status": "ok",
        "message": f"Retrieved {len(records)} verified mutual fund records.",
        "matched_fund_ids": ordered_verified_ids,
        "requested_fields": extract_requested_fields(query_for_embed),
        "records": records,
        "vector_hits": filtered_hits,
        "top_scores": top_scores,
        "sources": sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 metadata-filtered retrieval.")
    parser.add_argument("query", type=str, help="Natural language comparison query.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of diagnostic scores.")
    args = parser.parse_args()

    res = retrieve_for_comparison(args.query, top_k=args.top_k)
    print(f"Query: {args.query}")
    print(f"Status: {res['status']} | {res['message']}")
    print(f"Requested fields: {res['requested_fields']}")
    print("Top semantic scores (up to top 5):")
    for idx, hit in enumerate(res["top_scores"], start=1):
        print(
            f"  {idx}. {hit['scheme_name']} ({hit['fund_id']}) | "
            f"similarity={hit['similarity']} | distance={hit['distance']}"
        )
    if res["records"]:
        print("Verified CSV records retrieved:")
        for r in res["records"]:
            r5y = r["return_5y_pct"] if r["return_5y_pct"] == "Not Available" else f"{r['return_5y_pct']}%"
            print(
                f"  - {r['scheme_name']}: NAV=INR {r['nav_inr']} ({r['nav_date']}), "
                f"ER={r['expense_ratio_pct']}%, 1Y={r['return_1y_pct']}%, "
                f"3Y={r['return_3y_pct']}%, 5Y={r5y}, Risk={r['risk_level']}"
            )


if __name__ == "__main__":
    main()
