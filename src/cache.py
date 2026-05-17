"""Semantic cache for LLM answers, keyed by embedding similarity.

Strategy:
  - Compute the query embedding.
  - Compare against all cached query embeddings via cosine distance.
  - If the closest is below `distance_threshold`, return that cached answer.
  - Otherwise, miss; caller computes the answer and writes it back.

This is a deliberately simple implementation (no HNSW in Redis) — sufficient
for portfolio + interview demonstration. For production swap to RedisSearch /
RedisVL with HNSW indexes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import redis

from src.config import get_settings
from src.embeddings.factory import get_embeddings

_KEY_INDEX = "semcache:index"
_KEY_ENTRY = "semcache:entry:{h}"


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    return float(1.0 - (np.dot(a, b) / denom))


class SemanticCache:
    """Cache LLM answers keyed by embedding similarity over the input query."""

    def __init__(self) -> None:
        s = get_settings()
        self.enabled = s.semantic_cache_enabled
        self.ttl = s.semantic_cache_ttl_seconds
        self.threshold = s.semantic_cache_distance_threshold
        self.redis = redis.Redis.from_url(s.redis_url) if self.enabled else None
        self._embedder = get_embeddings() if self.enabled else None

    def _candidates(self) -> list[tuple[str, np.ndarray]]:
        if self.redis is None:
            return []
        out: list[tuple[str, np.ndarray]] = []
        for h_bytes in self.redis.smembers(_KEY_INDEX):
            h = h_bytes.decode()
            raw = self.redis.get(_KEY_ENTRY.format(h=h))
            if raw is None:
                self.redis.srem(_KEY_INDEX, h)
                continue
            entry = json.loads(raw)
            out.append((h, np.asarray(entry["embedding"], dtype=np.float32)))
        return out

    def get(self, query: str) -> dict[str, Any] | None:
        if not self.enabled or self._embedder is None or self.redis is None:
            return None
        q_emb = np.asarray(self._embedder.embed_query(query), dtype=np.float32)
        best: tuple[str, float] | None = None
        for h, emb in self._candidates():
            dist = _cosine_distance(q_emb, emb)
            if best is None or dist < best[1]:
                best = (h, dist)
        if best is None or best[1] > self.threshold:
            return None
        raw = self.redis.get(_KEY_ENTRY.format(h=best[0]))
        if raw is None:
            return None
        entry = json.loads(raw)
        entry["_cache_hit"] = True
        entry["_cache_distance"] = best[1]
        return entry

    def set(self, query: str, value: dict[str, Any]) -> None:
        if not self.enabled or self._embedder is None or self.redis is None:
            return
        q_emb = self._embedder.embed_query(query)
        h = _hash(query)
        payload = {**value, "embedding": list(q_emb), "query": query}
        self.redis.set(_KEY_ENTRY.format(h=h), json.dumps(payload), ex=self.ttl)
        self.redis.sadd(_KEY_INDEX, h)


_default_cache: SemanticCache | None = None


def get_cache() -> SemanticCache:
    global _default_cache
    if _default_cache is None:
        _default_cache = SemanticCache()
    return _default_cache


def cached(fn: Callable[[str], dict[str, Any]]) -> Callable[[str], dict[str, Any]]:
    """Decorator: wraps a single-arg function (question -> result dict)."""

    def wrapper(question: str) -> dict[str, Any]:
        cache = get_cache()
        hit = cache.get(question)
        if hit is not None:
            return hit
        result = fn(question)
        cache.set(question, result)
        return result

    return wrapper
