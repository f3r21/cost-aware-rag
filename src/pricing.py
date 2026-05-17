"""LLM / embedding pricing as USD per 1M tokens.

These are anchor prices for back-of-envelope cost estimation. Verify against
provider pages before using as a procurement signal:

  - OpenAI:    https://openai.com/api/pricing/
  - Google AI: https://ai.google.dev/pricing
  - Anthropic: https://www.anthropic.com/pricing

Last updated: 2026-05-16.
"""

from __future__ import annotations

from typing import NamedTuple


class LLMRate(NamedTuple):
    input_per_1m: float
    output_per_1m: float


# (provider, model) -> rate
LLM_PRICING: dict[tuple[str, str], LLMRate] = {
    ("openai", "gpt-4o-mini"): LLMRate(0.15, 0.60),
    ("openai", "gpt-4o"): LLMRate(2.50, 10.00),
    ("google", "gemini-2.0-flash"): LLMRate(0.10, 0.40),
    ("google", "gemini-2.5-pro"): LLMRate(1.25, 10.00),
    ("anthropic", "claude-haiku-4-5"): LLMRate(1.00, 5.00),
    ("anthropic", "claude-sonnet-4-6"): LLMRate(3.00, 15.00),
    ("groq", "llama-3.3-70b-versatile"): LLMRate(0.59, 0.79),
    ("groq", "llama-3.1-8b-instant"): LLMRate(0.05, 0.08),
    ("groq", "mixtral-8x7b-32768"): LLMRate(0.24, 0.24),
    ("ollama", "llama3.1:8b"): LLMRate(0.0, 0.0),
    ("ollama", "qwen2.5:7b"): LLMRate(0.0, 0.0),
}

# (backend, model) -> USD per 1M tokens
EMBEDDING_PRICING: dict[tuple[str, str], float] = {
    ("openai", "text-embedding-3-small"): 0.02,
    ("openai", "text-embedding-3-large"): 0.13,
    ("google", "text-embedding-004"): 0.15,
    ("local", "BAAI/bge-m3"): 0.0,
}


def llm_cost(provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
    """Return the USD cost of one LLM call. Unknown combos return 0.0."""
    rate = LLM_PRICING.get((provider, model))
    if rate is None:
        return 0.0
    return (input_tokens / 1_000_000) * rate.input_per_1m + (
        output_tokens / 1_000_000
    ) * rate.output_per_1m


def embedding_cost(backend: str, model: str, tokens: int) -> float:
    """Return the USD cost of embedding `tokens` units. Unknown combos return 0.0."""
    rate = EMBEDDING_PRICING.get((backend, model), 0.0)
    return (tokens / 1_000_000) * rate
