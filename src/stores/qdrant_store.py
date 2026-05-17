"""Qdrant store with dense + sparse hybrid search via QdrantVectorStore."""

from functools import lru_cache

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src.config import get_settings
from src.embeddings.factory import embedding_dimension, get_embeddings


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    s = get_settings()
    return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key or None)


def ensure_collection() -> None:
    """Create the Qdrant collection if it doesn't exist."""
    s = get_settings()
    client = get_client()
    if not client.collection_exists(s.qdrant_collection):
        client.create_collection(
            collection_name=s.qdrant_collection,
            vectors_config=VectorParams(size=embedding_dimension(), distance=Distance.COSINE),
        )


@lru_cache(maxsize=1)
def get_store() -> QdrantVectorStore:
    s = get_settings()
    return QdrantVectorStore(
        client=get_client(),
        collection_name=s.qdrant_collection,
        embedding=get_embeddings(),
        retrieval_mode=RetrievalMode.DENSE,
    )


def drop_collection() -> None:
    """Delete the Qdrant collection if it exists, so re-ingest starts clean."""
    s = get_settings()
    client = get_client()
    if client.collection_exists(s.qdrant_collection):
        client.delete_collection(s.qdrant_collection)
    get_store.cache_clear()


def index(chunks: list[Document]) -> int:
    """Index chunks into Qdrant. Returns count indexed."""
    ensure_collection()
    store = get_store()
    store.add_documents(chunks)
    return len(chunks)


def search(query: str, k: int | None = None) -> list[Document]:
    s = get_settings()
    store = get_store()
    return store.similarity_search(query, k=k or s.top_k_vector)
