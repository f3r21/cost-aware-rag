"""Embedding model factory. Returns a (cached) LangChain Embeddings instance."""

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from src.config import get_settings


def _select_device() -> str:
    """Pick the best available torch device: mps (Apple Silicon) > cuda > cpu.

    Hardcoding 'mps' breaks on any non-Apple host (Linux VM, CI); this falls back
    to cpu so the same image runs locally and in deployment.
    """
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001 - torch missing or probe failure → use CPU
        pass
    return "cpu"


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Return the embedding model configured via EMBEDDING_BACKEND.

    - local:  BAAI/bge-m3 via sentence-transformers (multilingual, 1024 dim, free).
    - openai: text-embedding-3-small (1536 dim, requires OPENAI_API_KEY, paid).
    - google: text-embedding-004 (768 dim, free tier via Google AI Studio).
    """
    s = get_settings()
    if s.embedding_backend == "local":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=s.local_embedding_model,
            model_kwargs={"device": _select_device()},
            encode_kwargs={"normalize_embeddings": True},
        )
    if s.embedding_backend == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=s.openai_embedding_model, api_key=s.openai_api_key)
    if s.embedding_backend == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=f"models/{s.google_embedding_model}", google_api_key=s.google_api_key
        )
    raise ValueError(f"Unknown embedding backend: {s.embedding_backend}")


def embedding_dimension() -> int:
    """Return the output dimensionality of the configured embedding model."""
    s = get_settings()
    if s.embedding_backend == "local":
        return 1024 if "bge-m3" in s.local_embedding_model.lower() else 768
    if s.embedding_backend == "openai":
        return 1536 if "small" in s.openai_embedding_model else 3072
    return 768
