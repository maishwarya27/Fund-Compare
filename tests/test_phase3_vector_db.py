"""Phase 3 tests for FastEmbed (BAAI/bge-small-en-v1.5 ONNX) and ChromaDB persistence."""

from pathlib import Path

import pytest

from src.config import CHROMA_COLLECTION_NAME, CHROMA_DIR, CHUNKS_JSONL_PATH
from src.phase3_vector_store import (
    build_vector_store,
    ensure_vector_store_ready,
    get_chroma_collection,
    query_vector_store,
)


def test_chroma_persisted_in_data_folder_with_four_docs():
    assert CHROMA_DIR.is_dir()
    collection = get_chroma_collection(CHROMA_DIR, CHROMA_COLLECTION_NAME)
    assert collection.count() == 4
    assert (collection.metadata or {}).get("hnsw:space") == "cosine"


def test_ec12_idempotent_upsert_no_duplicate_vectors():
    first_count = build_vector_store(chunks_path=CHUNKS_JSONL_PATH, chroma_dir=CHROMA_DIR)
    second_count = build_vector_store(chunks_path=CHUNKS_JSONL_PATH, chroma_dir=CHROMA_DIR)
    assert first_count == 4
    assert second_count == 4


def test_metadata_stored_and_filterable_by_fund_id():
    hits = query_vector_store(
        "expense ratio and returns",
        fund_ids=["hdfc-defence-fund-direct-growth", "hdfc-short-term-fund-direct-plan-growth"],
        n_results=4,
    )
    returned_ids = {hit["id"] for hit in hits}
    assert returned_ids == {
        "hdfc-defence-fund-direct-growth",
        "hdfc-short-term-fund-direct-plan-growth",
    }
    for hit in hits:
        meta = hit["metadata"]
        assert meta["fund_id"] == hit["id"]
        assert meta["source_url"].startswith("https://groww.in/mutual-funds/")
        assert len(meta["data_date"]) == 10 and meta["data_date"].startswith("202")


def test_ec14_ec15_cold_start_rebuild_and_missing_chunks(tmp_path: Path):
    cold_chroma = tmp_path / "chroma"
    collection = ensure_vector_store_ready(
        chunks_path=CHUNKS_JSONL_PATH,
        chroma_dir=cold_chroma,
    )
    assert collection.count() == 4

    with pytest.raises(FileNotFoundError):
        build_vector_store(
            chunks_path=tmp_path / "missing.jsonl",
            chroma_dir=tmp_path / "chroma2",
        )
