"""Langfuse callback factory. Returns [] if Langfuse is disabled or unconfigured."""

from langchain_core.callbacks import BaseCallbackHandler

from src.config import get_settings


def get_callbacks() -> list[BaseCallbackHandler]:
    """Return a list of LangChain callbacks. Empty when Langfuse is off."""
    s = get_settings()
    if not s.langfuse_enabled or not (s.langfuse_public_key and s.langfuse_secret_key):
        return []
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    # Langfuse v3+ moved the handler to langfuse.langchain and split auth out of
    # it: the client is initialised separately. pydantic-settings reads .env into
    # Settings (not os.environ), so the SDK's own env autodetection would miss
    # the keys — pass them explicitly here. CallbackHandler() then binds to this
    # client.
    Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key,
        host=s.langfuse_host,
    )
    return [CallbackHandler()]


def flush_callbacks(callbacks: list[BaseCallbackHandler]) -> None:
    """Flush pending Langfuse traces before a short-lived process exits.

    Langfuse v3+ flushes via the client, not the handler.
    """
    if not callbacks:
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:  # noqa: BLE001 - flushing must never break a CLI run
        pass
