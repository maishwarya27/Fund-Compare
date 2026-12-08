"""Phase 3: Generate FastEmbed (BAAI/bge-small-en-v1.5) embeddings and persist to ChromaDB."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
from fastembed import TextEmbedding

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CHUNKS_JSONL_PATH,
    EMBEDDING_MODEL_NAME,
)
from src.phase2_chunker import REQUIRED_METADATA_KEYS, load_fund_chunks


@lru_cache(maxsize=1)
def get_embedder(model_name: str = EMBEDDING_MODEL_NAME) -> TextEmbedding:
    """Return a cached singleton FastEmbed ONNX TextEmbedding instance."""
    return TextEmbedding(model_name=model_name)


def get_chroma_collection(
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> chromadb.Collection:
    """Open or create the persistent cosine-similarity ChromaDB collection."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def embed_texts(texts: list[str], model_name: str = EMBEDDING_MODEL_NAME) -> list[list[float]]:
    """Compute CPU ONNX embeddings for a list of strings."""
    if not texts:
        return []
    embedder = get_embedder(model_name)
    return [vec.tolist() for vec in embedder.embed(texts)]


def build_vector_store(
    *,
    chunks_path: Path = CHUNKS_JSONL_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> int:
    """Embed all chunks from JSONL and upsert into persistent ChromaDB by fund_id."""
    chunks = load_fund_chunks(chunks_path)
    if not chunks:
        raise ValueError(f"Chunks file is empty: {chunks_path}")

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str]] = []

    for chunk in chunks:
        meta = chunk.get("metadata") or {}
        for key in REQUIRED_METADATA_KEYS:
            if not meta.get(key):
                raise ValueError(f"Missing required metadata '{key}' in chunk {chunk.get('id')}")
        ids.append(str(chunk["id"]))
        documents.append(str(chunk["text"]))
        metadatas.append({str(k): str(v) for k, v in meta.items()})

    embeddings = embed_texts(documents, model_name=model_name)
    collection = get_chroma_collection(chroma_dir=chroma_dir, collection_name=collection_name)
    existing = collection.get(include=[])
    stale_ids = [eid for eid in (existing.get("ids") or []) if eid not in set(ids)]
    if stale_ids:
        collection.delete(ids=stale_ids)
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return collection.count()


def ensure_vector_store_ready(
    *,
    chunks_path: Path = CHUNKS_JSONL_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> chromadb.Collection:
    """Ensure ChromaDB collection is populated (rebuilding from JSONL on cold start)."""
    collection = get_chroma_collection(chroma_dir=chroma_dir, collection_name=collection_name)
    if collection.count() == 0:
        build_vector_store(
            chunks_path=chunks_path,
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            model_name=model_name,
        )
        collection = get_chroma_collection(chroma_dir=chroma_dir, collection_name=collection_name)
    return collection


def query_vector_store(
    query_text: str,
    *,
    fund_ids: list[str] | None = None,
    n_results: int = 4,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> list[dict[str, Any]]:
    """Query persistent ChromaDB with optional fund_id metadata filter."""
    collection = ensure_vector_store_ready(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        model_name=model_name,
    )
    total = collection.count()
    if total == 0:
        return []

    query_embedding = embed_texts([query_text], model_name=model_name)[0]
    where_filter: dict[str, Any] | None = None
    if fund_ids:
        where_filter = (
            {"fund_id": fund_ids[0]}
            if len(fund_ids) == 1
            else {"fund_id": {"$in": fund_ids}}
        )
        effective_n = min(n_results, len(fund_ids), total)
    else:
        effective_n = min(n_results, total)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=effective_n,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    hits: list[dict[str, Any]] = []
    res_ids = results.get("ids", [[]])[0]
    res_docs = results.get("documents", [[]])[0]
    res_metas = results.get("metadatas", [[]])[0]
    res_dists = results.get("distances", [[]])[0]

    for doc_id, doc_text, meta, dist in zip(res_ids, res_docs, res_metas, res_dists):
        cosine_sim = round(1.0 - float(dist), 4)
        hits.append(
            {
                "id": doc_id,
                "distance": round(float(dist), 4),
                "similarity": cosine_sim,
                "metadata": meta,
                "document": doc_text,
            }
        )
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and query FundCompare ChromaDB vector store.")
    parser.add_argument("--query", type=str, default="", help="Optional test search query.")
    args = parser.parse_args()

    count = build_vector_store()
    print(f"Indexed {count} documents into {CHROMA_DIR} (collection='{CHROMA_COLLECTION_NAME}')")
    if args.query:
        hits = query_vector_store(args.query)
        print(f"Search results for {args.query!r}:")
        for idx, hit in enumerate(hits, start=1):
            meta = hit["metadata"]
            print(
                f"  {idx}. {meta['scheme_name']} ({hit['id']}) | "
                f"similarity={hit['similarity']} | distance={hit['distance']}"
            )


if __name__ == "__main__":
    main()
