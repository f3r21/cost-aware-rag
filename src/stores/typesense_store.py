"""Typesense lexical (BM25) store.

Design choice: Typesense here is keyword-only. Semantic retrieval lives in Qdrant.
Application-layer RRF (src/retrieval/hybrid.py) fuses both. This keeps Typesense
schema creation instant (no embedding model download inside the container) and
makes the lexical-vs-semantic comparison clean in the benchmark.
"""

from __future__ import annotations

from functools import lru_cache

import typesense
from langchain_core.documents import Document

from src.config import get_settings


@lru_cache(maxsize=1)
def get_client() -> typesense.Client:
    s = get_settings()
    return typesense.Client(
        {
            "nodes": [
                {
                    "host": s.typesense_host,
                    "port": s.typesense_port,
                    "protocol": s.typesense_protocol,
                }
            ],
            "api_key": s.typesense_api_key,
            "connection_timeout_seconds": 60,
        }
    )


def ensure_collection() -> None:
    """Create the Typesense collection (keyword-only schema). Idempotent."""
    s = get_settings()
    client = get_client()
    existing = [c["name"] for c in client.collections.retrieve()]
    if s.typesense_collection in existing:
        return
    schema = {
        "name": s.typesense_collection,
        "fields": [
            {"name": "content", "type": "string"},
            {"name": "source", "type": "string", "facet": True},
            {"name": "doc_id", "type": "string", "facet": True},
            {"name": "page", "type": "int32", "facet": True, "optional": True},
            {"name": "chunk_id", "type": "int32"},
        ],
        "default_sorting_field": "chunk_id",
    }
    client.collections.create(schema)


def drop_collection() -> None:
    """Delete the Typesense collection if it exists. Idempotent."""
    s = get_settings()
    client = get_client()
    try:
        client.collections[s.typesense_collection].delete()
    except typesense.exceptions.ObjectNotFound:
        pass


def index(chunks: list[Document]) -> int:
    """Bulk-index chunks into Typesense for keyword retrieval."""
    if not chunks:
        return 0
    ensure_collection()
    s = get_settings()
    client = get_client()
    docs = [
        {
            "content": c.page_content,
            "source": c.metadata.get("source", ""),
            "doc_id": c.metadata.get("doc_id", ""),
            "page": int(c.metadata.get("page", 0)),
            "chunk_id": int(c.metadata.get("chunk_id", i)),
        }
        for i, c in enumerate(chunks)
    ]
    client.collections[s.typesense_collection].documents.import_(docs, {"action": "upsert"})
    return len(chunks)


def search(query: str, k: int | None = None) -> list[Document]:
    """Keyword (BM25) search on `content` field.

    Returns [] when the collection does not exist yet (graceful degradation
    so that semantic-only retrieval still answers).
    """
    s = get_settings()
    client = get_client()
    params = {
        "q": query,
        "query_by": "content",
        "limit": k or s.top_k_lexical,
    }
    try:
        res = client.collections[s.typesense_collection].documents.search(params)
    except typesense.exceptions.ObjectNotFound:
        return []
    return [
        Document(
            page_content=h["document"]["content"],
            metadata={
                "source": h["document"].get("source", ""),
                "doc_id": h["document"].get("doc_id", ""),
                "page": h["document"].get("page", 0),
                "chunk_id": h["document"].get("chunk_id", 0),
                "retriever": "typesense",
            },
        )
        for h in res.get("hits", [])
    ]
