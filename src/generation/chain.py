"""RAG generation chain with grounded answers, citations, cost tracking and tracing."""

from __future__ import annotations

import time

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

from src.cache import cached
from src.config import get_settings
from src.generation.llm import get_llm, get_llm_model_name
from src.metrics import get_metrics
from src.observability import flush_callbacks, get_callbacks
from src.pricing import llm_cost
from src.retrieval.hybrid import retrieve

SYSTEM_PROMPT = """Eres un asistente experto que responde preguntas técnicas basándote ESTRICTAMENTE en el contexto proporcionado.

Reglas:
1. Si la respuesta no está en el contexto, responde "No tengo información suficiente en los documentos para responder esa pregunta."
2. Cita las fuentes usando el formato [doc_id:chunk_id] al final de cada afirmación relevante.
3. No inventes datos, números ni nombres que no aparezcan en el contexto.
4. Responde en el mismo idioma de la pregunta.
"""

USER_TEMPLATE = """Pregunta: {question}

Contexto:
{context}

Responde con citas inline."""


def _format_context(docs: list[Document]) -> str:
    blocks = []
    for d in docs:
        ref = f"{d.metadata.get('doc_id', '?')}:{d.metadata.get('chunk_id', '?')}"
        page = d.metadata.get("page")
        page_str = f" (p.{page})" if page is not None else ""
        blocks.append(f"[{ref}]{page_str}\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)


def _extract_usage(msg: AIMessage) -> tuple[int, int]:
    """Pull (input_tokens, output_tokens) from an AIMessage. Returns (0,0) if absent."""
    usage = getattr(msg, "usage_metadata", None) or {}
    return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


def _ask_uncached(question: str) -> dict:
    """Run retrieval + LLM and return answer, sources, cost, latency."""
    settings = get_settings()
    t0 = time.perf_counter()
    docs = retrieve(question)
    context = _format_context(docs)
    t_retrieval = time.perf_counter() - t0

    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("user", USER_TEMPLATE)]
    )
    llm = get_llm()
    callbacks = get_callbacks()
    t1 = time.perf_counter()
    msg: AIMessage = (prompt | llm).invoke(
        {"context": context, "question": question},
        config={"callbacks": callbacks},
    )
    t_generation = time.perf_counter() - t1
    flush_callbacks(callbacks)

    input_tokens, output_tokens = _extract_usage(msg)
    provider = settings.llm_provider
    model = get_llm_model_name()
    cost_usd = llm_cost(provider, model, input_tokens, output_tokens)

    answer = msg.content if isinstance(msg.content, str) else str(msg.content)

    total_ms = (time.perf_counter() - t0) * 1000

    get_metrics().record(
        cost_usd=cost_usd,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=total_ms,
        cache_hit=False,
    )

    return {
        "question": question,
        "answer": answer,
        "sources": [
            {
                "doc_id": d.metadata.get("doc_id"),
                "chunk_id": d.metadata.get("chunk_id"),
                "page": d.metadata.get("page"),
                "source": d.metadata.get("source"),
            }
            for d in docs
        ],
        "cost": {
            "provider": provider,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_usd": round(cost_usd, 8),
        },
        "latency_ms": {
            "retrieval": round(t_retrieval * 1000, 1),
            "generation": round(t_generation * 1000, 1),
            "total": round(total_ms, 1),
        },
        "cache_hit": False,
    }


@cached
def ask(question: str) -> dict:
    """Single-shot QA with semantic cache, Langfuse tracing, and cost tracking."""
    return _ask_uncached(question)


def ask_recording_cache(question: str) -> dict:
    """Same as `ask`, but if a cache hit is returned, still record the metric.

    Used by the CLI / API to keep aggregate stats honest.
    """
    result = ask(question)
    if result.get("_cache_hit"):
        get_metrics().record(
            cost_usd=0.0,
            input_tokens=0,
            output_tokens=0,
            latency_ms=result.get("latency_ms", {}).get("total", 0.0),
            cache_hit=True,
        )
        result["cache_hit"] = True
    return result
