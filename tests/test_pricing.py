import pytest

from src.pricing import EMBEDDING_PRICING, LLM_PRICING, embedding_cost, llm_cost


def test_llm_cost_uses_per_million_rates():
    # 1M input + 1M output tokens costs exactly the listed rates.
    rate = LLM_PRICING[("openai", "gpt-4o-mini")]
    assert llm_cost("openai", "gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(
        rate.input_per_1m + rate.output_per_1m
    )


def test_llm_cost_groq_benchmark_tokens():
    # Token counts from eval_results/benchmark.md: 1676 in, 279 out at $0.59 / $0.79 per 1M.
    expected = 1676 * 0.59 / 1_000_000 + 279 * 0.79 / 1_000_000
    assert llm_cost("groq", "llama-3.3-70b-versatile", 1676, 279) == pytest.approx(expected)
    assert expected == pytest.approx(0.00120925)


def test_llm_cost_local_model_is_free():
    assert llm_cost("ollama", "llama3.1:8b", 10_000, 10_000) == 0.0


def test_llm_cost_unknown_model_returns_zero():
    assert llm_cost("acme", "does-not-exist", 1_000, 1_000) == 0.0


def test_llm_cost_zero_tokens():
    assert llm_cost("openai", "gpt-4o", 0, 0) == 0.0


def test_llm_cost_is_linear_in_tokens():
    single = llm_cost("anthropic", "claude-haiku-4-5", 700, 300)
    double = llm_cost("anthropic", "claude-haiku-4-5", 1400, 600)
    assert double == pytest.approx(2 * single)


def test_output_tokens_priced_separately_from_input():
    in_only = llm_cost("openai", "gpt-4o", 1_000_000, 0)
    out_only = llm_cost("openai", "gpt-4o", 0, 1_000_000)
    assert in_only == pytest.approx(2.50)
    assert out_only == pytest.approx(10.00)


def test_embedding_cost():
    assert embedding_cost("openai", "text-embedding-3-small", 1_000_000) == pytest.approx(0.02)
    assert embedding_cost("openai", "text-embedding-3-small", 500_000) == pytest.approx(0.01)


def test_embedding_cost_local_and_unknown_are_free():
    assert embedding_cost("local", "BAAI/bge-m3", 1_000_000) == 0.0
    assert embedding_cost("acme", "unknown", 1_000_000) == 0.0


def test_pricing_tables_have_no_negative_rates():
    for rate in LLM_PRICING.values():
        assert rate.input_per_1m >= 0
        assert rate.output_per_1m >= 0
    assert all(v >= 0 for v in EMBEDDING_PRICING.values())
