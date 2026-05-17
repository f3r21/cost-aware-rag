"""Application-layer hybrid retrieval: fuse Qdrant + Typesense results via RRF."""

from langchain_core.documents import Document

from src.config import get_settings
from src.stores import qdrant_store, typesense_store


def _doc_key(d: Document) -> str:
    return f"{d.metadata.get('doc_id', '')}:{d.metadata.get('chunk_id', '')}"


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]], k: int = 60
) -> list[tuple[Document, float]]:
    """RRF fusion. Returns documents ordered by fused score, descending."""
    scores: dict[str, float] = {}
    seen: dict[str, Document] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            key = _doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            seen.setdefault(key, doc)
    fused = [(seen[key], score) for key, score in scores.items()]
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused


def retrieve(query: str, k_final: int = 6) -> list[Document]:
    """Run both backends in parallel and fuse with RRF.

    Returns top k_final documents after fusion.
    """
    s = get_settings()
    vector_hits = qdrant_store.search(query, k=s.top_k_vector)
    lexical_hits = typesense_store.search(query, k=s.top_k_lexical)
    fused = reciprocal_rank_fusion([vector_hits, lexical_hits], k=s.rrf_k)
    return [doc for doc, _ in fused[:k_final]]
