"""LLM factory. Returns a LangChain chat model based on LLM_PROVIDER."""

from langchain_core.language_models import BaseChatModel

from src.config import get_settings


_DEFAULT_MODEL_BY_PROVIDER = {
    "google": "gemini-2.0-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
}


def get_llm_model_name() -> str:
    """Return the model id active for the configured provider."""
    s = get_settings()
    if s.llm_provider == "ollama":
        return s.ollama_model
    if s.llm_provider == "groq":
        return s.groq_model
    return _DEFAULT_MODEL_BY_PROVIDER.get(s.llm_provider, "unknown")


def get_llm(temperature: float = 0.1) -> BaseChatModel:
    """Return the chat model configured via LLM_PROVIDER.

    google:    Gemini 2.0 Flash (free tier, default).
    openai:    gpt-4o-mini (paid).
    anthropic: Claude Haiku 4.5 (paid).
    ollama:    100% local (requires `ollama pull <model>`).
    """
    s = get_settings()
    if s.llm_provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=_DEFAULT_MODEL_BY_PROVIDER["google"],
            temperature=temperature,
            api_key=s.google_api_key,
        )
    if s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=_DEFAULT_MODEL_BY_PROVIDER["openai"],
            temperature=temperature,
            api_key=s.openai_api_key,
        )
    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=_DEFAULT_MODEL_BY_PROVIDER["anthropic"],
            temperature=temperature,
            api_key=s.anthropic_api_key,
        )
    if s.llm_provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=s.groq_model, temperature=temperature, api_key=s.groq_api_key)
    if s.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=s.ollama_model, base_url=s.ollama_base_url, temperature=temperature)
    raise ValueError(f"Unknown LLM provider: {s.llm_provider}")
