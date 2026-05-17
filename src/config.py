"""Centralized configuration loaded from env vars (.env)."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    llm_provider: Literal["openai", "google", "anthropic", "groq", "ollama"] = "groq"
    openai_api_key: str | None = None
    google_api_key: str | None = None
    anthropic_api_key: str | None = None
    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    ollama_model: str = "llama3.1:8b"
    ollama_base_url: str = "http://localhost:11434"

    # Embeddings
    embedding_backend: Literal["local", "openai", "google"] = "local"
    local_embedding_model: str = "BAAI/bge-m3"
    openai_embedding_model: str = "text-embedding-3-small"
    google_embedding_model: str = "text-embedding-004"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "papers_dense"

    # Typesense
    typesense_host: str = "localhost"
    typesense_port: int = 8108
    typesense_protocol: str = "http"
    typesense_api_key: str = "xyz"
    typesense_collection: str = "papers_hybrid"

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Retrieval
    top_k_vector: int = 8
    top_k_lexical: int = 8
    rrf_k: int = 60
    use_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"

    # Semantic cache
    redis_url: str = "redis://localhost:6379/0"
    semantic_cache_enabled: bool = True
    semantic_cache_ttl_seconds: int = 3600
    semantic_cache_distance_threshold: float = 0.15

    # Observability
    langfuse_enabled: bool = True
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "http://localhost:3000"

    # API
    api_key: str = "changeme"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
