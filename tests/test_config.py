import pytest
from pydantic import ValidationError

from src.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    # Run from an empty dir so a developer's local .env is never read,
    # and drop any env vars that would override the defaults under test.
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults_need_no_keys():
    s = Settings()
    assert s.llm_provider == "groq"
    assert s.groq_model == "llama-3.3-70b-versatile"
    assert s.embedding_backend == "local"
    assert s.local_embedding_model == "BAAI/bge-m3"
    assert s.rrf_k == 60
    assert (s.top_k_vector, s.top_k_lexical) == (8, 8)
    assert (s.chunk_size, s.chunk_overlap) == (1000, 200)
    assert s.groq_api_key is None
    assert s.openai_api_key is None


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("RRF_K", "10")
    monkeypatch.setenv("SEMANTIC_CACHE_ENABLED", "false")
    s = Settings()
    assert s.llm_provider == "ollama"
    assert s.rrf_k == 10
    assert s.semantic_cache_enabled is False


def test_env_file_is_read(tmp_path):
    (tmp_path / ".env").write_text("LLM_PROVIDER=openai\nTOP_K_VECTOR=3\nUNRELATED=1\n")
    s = Settings()
    assert s.llm_provider == "openai"
    assert s.top_k_vector == 3


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "not-a-provider")
    with pytest.raises(ValidationError):
        Settings()


def test_invalid_int_is_rejected(monkeypatch):
    monkeypatch.setenv("RRF_K", "sixty")
    with pytest.raises(ValidationError):
        Settings()


def test_get_settings_is_cached_until_cleared(monkeypatch):
    first = get_settings()
    assert get_settings() is first
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert get_settings().llm_provider == first.llm_provider
    get_settings.cache_clear()
    assert get_settings().llm_provider == "anthropic"
