"""FastAPI service exposing /ask, /metrics and /health."""

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from src.config import get_settings
from src.generation.chain import ask_recording_cache
from src.metrics import get_metrics

app = FastAPI(title="Cost-aware RAG · LangChain + Qdrant + Typesense", version="0.1.0")


class AskRequest(BaseModel):
    question: str


class Source(BaseModel):
    doc_id: str | None = None
    chunk_id: int | None = None
    page: int | None = None
    source: str | None = None


class Cost(BaseModel):
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    total_usd: float


class Latency(BaseModel):
    retrieval: float
    generation: float
    total: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    cost: Cost
    latency_ms: Latency
    cache_hit: bool


def verify_api_key(x_api_key: str = Header(default="")) -> None:
    if x_api_key != get_settings().api_key:
        raise HTTPException(status_code=401, detail="invalid api key")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/metrics", dependencies=[Depends(verify_api_key)])
def metrics() -> dict:
    return get_metrics().snapshot()


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(verify_api_key)])
def ask_endpoint(req: AskRequest) -> AskResponse:
    result = ask_recording_cache(req.question)
    # Cache hits won't carry cost/latency in the same shape; normalize.
    result.setdefault(
        "cost",
        {
            "provider": "cache",
            "model": "cache",
            "input_tokens": 0,
            "output_tokens": 0,
            "total_usd": 0.0,
        },
    )
    result.setdefault("latency_ms", {"retrieval": 0.0, "generation": 0.0, "total": 0.0})
    result.setdefault("cache_hit", False)
    return AskResponse(**result)
