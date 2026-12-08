"""Phase 11: Manage user-supplied Groww mutual fund dataset links beyond the default 5 slots."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CHUNKS_JSONL_PATH,
    CLEANED_CSV_PATH,
    DATA_DIR,
    RAW_DATA_DIR,
    SCHEDULER_STATUS_PATH,
    SOURCES_CREDITS_PATH,
    SUPPLIED_GROWW_SLOTS,
    VALIDATION_REPORT_PATH,
)
from src.phase1_data_loader import fetch_raw_html
from src.phase9_scheduler import run_scheduled_refresh

CUSTOM_SLOTS_PATH = DATA_DIR / "custom_slots.json"

_VALID_GROWW_MF_PATH_RE = re.compile(r"^/mutual-funds/[a-z0-9-]+/?$", re.I)


def validate_groww_fund_url(raw_url: str) -> str:
    """Validate and normalize a user-supplied Groww mutual fund page URL."""
    url = (raw_url or "").strip().split("?")[0].split("#")[0].rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("URL must start with https://groww.in/mutual-funds/...")
    if parsed.netloc.lower() not in {"groww.in", "www.groww.in"}:
        raise ValueError(
            "Only verified Groww mutual fund links (https://groww.in/mutual-funds/<scheme-slug>) are supported."
        )
    if not _VALID_GROWW_MF_PATH_RE.match(parsed.path):
        raise ValueError(
            "Please provide a specific Groww mutual fund scheme URL like "
            "https://groww.in/mutual-funds/parag-parikh-flexi-cap-fund-direct-growth"
        )
    return f"https://groww.in{parsed.path}"


def load_custom_links(custom_path: Path = CUSTOM_SLOTS_PATH) -> list[str]:
    """Return normalized list of user-added Groww mutual fund URLs."""
    if not custom_path.is_file():
        return []
    try:
        data = json.loads(custom_path.read_text(encoding="utf-8"))
        urls = data.get("urls") if isinstance(data, dict) else []
        if not isinstance(urls, list):
            return []
        return [str(u).strip().rstrip("/") for u in urls if str(u).strip()]
    except Exception:
        return []


def save_custom_links(urls: list[str], custom_path: Path = CUSTOM_SLOTS_PATH) -> None:
    """Persist normalized user-added Groww mutual fund URLs."""
    clean = list(dict.fromkeys(u.strip().rstrip("/") for u in urls if u.strip()))
    if not clean:
        custom_path.unlink(missing_ok=True)
        return
    custom_path.parent.mkdir(parents=True, exist_ok=True)
    custom_path.write_text(json.dumps({"urls": clean}, indent=2) + "\n", encoding="utf-8")


def build_effective_slots(
    *,
    base_slots: list[tuple[int, str]] = SUPPLIED_GROWW_SLOTS,
    custom_path: Path = CUSTOM_SLOTS_PATH,
) -> list[tuple[int, str]]:
    """Merge default supplied slots with user-added custom Groww URLs.

    The first custom URL automatically fills Slot 5 (which duplicates Slot 4 by default);
    additional custom URLs are appended cleanly as Slot 6, Slot 7, etc.
    """
    custom_urls = load_custom_links(custom_path)
    slots = [(slot, url.rstrip("/")) for slot, url in base_slots]
    if not custom_urls:
        return slots

    remaining = list(custom_urls)
    # Replace duplicate Slot 5 with first custom URL if Slot 5 duplicates Slot 4
    if len(slots) >= 5 and slots[4][1] == slots[3][1]:
        slots[4] = (5, remaining.pop(0))

    existing_urls = {u for _, u in slots}
    next_slot = max((s for s, _ in slots), default=0) + 1
    for url in remaining:
        if url not in existing_urls:
            slots.append((next_slot, url))
            existing_urls.add(url)
            next_slot += 1
    return slots


def add_custom_fund_url(
    raw_url: str,
    *,
    fetcher: Callable[[str, Path], None] = fetch_raw_html,
    custom_path: Path = CUSTOM_SLOTS_PATH,
    raw_dir: Path = RAW_DATA_DIR,
    csv_path: Path = CLEANED_CSV_PATH,
    chunks_path: Path = CHUNKS_JSONL_PATH,
    sources_path: Path = SOURCES_CREDITS_PATH,
    report_path: Path = VALIDATION_REPORT_PATH,
    status_path: Path = SCHEDULER_STATUS_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    base_slots: list[tuple[int, str]] = SUPPLIED_GROWW_SLOTS,
) -> dict[str, Any]:
    """Validate, fetch, persist, and re-index a user-provided Groww mutual fund URL."""
    norm_url = validate_groww_fund_url(raw_url)
    current_effective = build_effective_slots(base_slots=base_slots, custom_path=custom_path)
    current_urls = {u for _, u in current_effective}
    if norm_url in current_urls:
        return {
            "status": "duplicate",
            "message": f"This Groww fund URL is already loaded in the dataset ({norm_url}).",
            "url": norm_url,
        }

    # Pre-validate fetch/parse before adding URL to custom list
    slug = norm_url.rstrip("/").split("/")[-1]
    existing_custom = load_custom_links(custom_path)
    updated_custom = [*existing_custom, norm_url]
    save_custom_links(updated_custom, custom_path=custom_path)

    new_slots = build_effective_slots(base_slots=base_slots, custom_path=custom_path)
    refresh_res = run_scheduled_refresh(
        fetch_live=True,
        fetcher=fetcher,
        raw_dir=raw_dir,
        csv_path=csv_path,
        chunks_path=chunks_path,
        sources_path=sources_path,
        report_path=report_path,
        status_path=status_path,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        supplied_slots=new_slots,
    )

    if refresh_res.get("status") != "Healthy" or norm_url in (refresh_res.get("failed_urls") or []):
        # Roll back custom list on failed fetch/parse
        save_custom_links(existing_custom, custom_path=custom_path)
        reasons = "; ".join(refresh_res.get("failure_reasons") or [])
        raise ValueError(
            f"Could not load Groww mutual fund data from {norm_url}. {reasons or refresh_res.get('message', '')}".strip()
        )

    return {
        "status": "ok",
        "message": f"Added and indexed custom Groww fund ({slug}).",
        "fund_id": slug,
        "url": norm_url,
        "scheduler": refresh_res,
    }


def remove_custom_fund_url(
    raw_url: str,
    *,
    custom_path: Path = CUSTOM_SLOTS_PATH,
    raw_dir: Path = RAW_DATA_DIR,
    csv_path: Path = CLEANED_CSV_PATH,
    chunks_path: Path = CHUNKS_JSONL_PATH,
    sources_path: Path = SOURCES_CREDITS_PATH,
    report_path: Path = VALIDATION_REPORT_PATH,
    status_path: Path = SCHEDULER_STATUS_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    base_slots: list[tuple[int, str]] = SUPPLIED_GROWW_SLOTS,
) -> dict[str, Any]:
    """Remove a user-added Groww mutual fund URL and re-sync CSV/ChromaDB from remaining snapshots."""
    norm_url = raw_url.strip().rstrip("/")
    existing_custom = load_custom_links(custom_path)
    if norm_url not in existing_custom:
        return {
            "status": "not_found",
            "message": "Default base Groww links cannot be removed; only custom-added links can be removed.",
        }

    remaining_custom = [u for u in existing_custom if u != norm_url]
    save_custom_links(remaining_custom, custom_path=custom_path)
    new_slots = build_effective_slots(base_slots=base_slots, custom_path=custom_path)

    # Purge stale removed doc cleanly by resetting vector store collection on rebuild via cached HTMLs
    refresh_res = run_scheduled_refresh(
        fetch_live=False,
        raw_dir=raw_dir,
        csv_path=csv_path,
        chunks_path=chunks_path,
        sources_path=sources_path,
        report_path=report_path,
        status_path=status_path,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        supplied_slots=new_slots,
    )
    return {
        "status": "ok",
        "message": f"Removed custom Groww fund link ({norm_url}).",
        "scheduler": refresh_res,
    }
