# Cost-aware RAG · LangChain + Qdrant + Typesense

A RAG implementation built around a single question most portfolio projects ignore: **how much does each answer cost?**

Every response includes input/output tokens, USD spent and per-stage latency. The CLI ships a `benchmark` command that re-runs the same question across every configured (provider, model) combination and produces a comparable `$ / answer · p50 ms` table. The README's [pricing notes](#pricing-snapshot-may-2026) and [back-of-envelope](#target-operating-point) sections frame the design the way a hiring manager actually thinks about LLM systems in production.

The retrieval layer is dual-stack on purpose — dense (Qdrant) plus lexical+semantic hybrid (Typesense) — because answering *"which retrieval gives the best $/quality"* requires both backends actually wired in, not just mentioned.

> **Live demo:** [`http://104.155.151.105:8080/health`](http://104.155.151.105:8080/health) — open. The `/ask` endpoint needs an `X-API-Key` header:
>
> ```bash
> curl -X POST http://104.155.151.105:8080/ask \
>   -H "Content-Type: application/json" -H "X-API-Key: <key>" \
>   -d '{"question":"¿Qué es el cold-start en el autoescalado de microservicios?"}'
> ```
>
> Deployed on a single GCE VM via docker-compose — see [Deployment](#deployment).

## Demo

A single `ask` call: grounded answer, inline `[doc:chunk]` citations, and the cost & latency panel.

![CLI ask with cost & latency panel](docs/img/cli-ask.png)

Each call is traced end-to-end in Langfuse Cloud — tokens per step, latency breakdown, and the full prompt.

![Langfuse trace](docs/img/langfuse-trace.png)

The `benchmark` command runs one question across every configured provider and emits a comparable cost/latency table. Measured over a 69-PDF corpus on Kubernetes microservice autoscaling (6,452 chunks):

| provider | model                   | p50 ms  | in tok | out tok | cost/answer | in $/1M | out $/1M |
|----------|-------------------------|---------|--------|---------|-------------|---------|----------|
| groq     | llama-3.3-70b-versatile | 1426.2  | 1676   | 308     | $0.001232   | 0.59    | 0.79     |
| ollama   | llama3.1:8b (local)     | 26267.6 | 1656   | 429     | $0.000000   | 0.00    | 0.00     |

Hosted Llama 3.3 70B on Groq answers **~18× faster** than a local Llama 3.1 8B on an Apple M2 (1.4 s vs 26 s), at ~$0.0012/answer; the local model is free but slow — the exact latency/cost trade-off this project exists to measure.

## Architecture

```
                +-------------------+
                |    FastAPI /ask   |
                +---------+---------+
                          |
                          v
                +-------------------+
                |  LangChain chain  |   <-- generation with citations
                +---------+---------+
                          |
                          v
        +-----------------+-----------------+
        |       Hybrid retrieval (RRF)      |
        +--------+----------------+---------+
                 |                |
                 v                v
        +--------+----+    +------+----------+
        |   Qdrant    |    |    Typesense    |
        |  (dense +   |    |  (lexical BM25  |
        |   sparse)   |    |   + semantic)   |
        +-------------+    +-----------------+
                 ^                ^
                 |                |
                 +--------+-------+
                          |
                +---------+---------+
                |  Embeddings layer |
                |  BGE-M3 / OpenAI  |
                +---------+---------+
                          ^
                          |
                +---------+---------+
                |  Ingestion (PDF)  |
                |  loader + splitter|
                +-------------------+
```

## Stack

- Python 3.12, [uv](https://docs.astral.sh/uv/) for package management
- LangChain 0.3+ (LCEL chains)
- Qdrant 1.12+ (hybrid via Query API)
- Typesense 28+ (rank fusion 0.7 keyword + 0.3 semantic)
- Embeddings: BAAI/bge-m3 (local, multilingual ES/EN) + OpenAI text-embedding-3-small
- LLM: configurable — Groq (default), OpenAI, Gemini, Anthropic, Ollama (local) via LangChain
- Observability: Langfuse Cloud (free tier)
- RAGAS for evaluation
- FastAPI + Docker + docker-compose (single-VM deploy)

## Quickstart (zero-cost path)

This project ships configured to run at **$0**: Gemini 2.0 Flash via Google AI Studio
free tier + local BGE-M3 embeddings on Apple Silicon (MPS). No paid API key needed.

```bash
# 1. Get a free Google AI Studio key
#    https://aistudio.google.com/apikey

# 2. Copy env template and paste your key
cp .env.example .env
$EDITOR .env   # set GOOGLE_API_KEY=...

# 3. Bring up Qdrant + Typesense (Docker required)
docker compose up -d

# 4. Install Python deps with uv
uv sync

# 5. Drop your PDFs into data/raw/
cp ~/my-papers/*.pdf data/raw/

# 6. Ingest (embed + index in both Qdrant and Typesense)
uv run python -m src.cli ingest

# 7. Query
uv run python -m src.cli ask "¿Cuáles son las contribuciones principales de PBScaler?"

# 8. Run API
uv run uvicorn src.api.main:app --reload

# 9. Evaluate with RAGAS (also free, uses Gemini as judge)
uv run python -m src.cli eval
```

### Costos por componente

| Componente             | Default          | Costo  | Alternativas                         |
| ---------------------- | ---------------- | ------ | ------------------------------------ |
| LLM                    | Gemini 2.0 Flash | $0     | OpenAI gpt-4o-mini, Claude Haiku, Ollama |
| Embeddings             | BGE-M3 local     | $0     | OpenAI 3-small, Google text-embedding-004 |
| Vector DB              | Qdrant en Docker | $0     | Qdrant Cloud (paid)                  |
| Search engine          | Typesense Docker | $0     | Typesense Cloud (paid)               |
| Evaluation judge       | Gemini (mismo key) | $0   | OpenAI / Anthropic                   |

### Fully offline (sin internet)

Si quieres correr sin conexión, instala [Ollama](https://ollama.com) y descarga un
modelo local. Tu Mac M2 24GB corre cómodo modelos hasta 14B parámetros con Q4:

```bash
brew install ollama
ollama pull llama3.1:8b
# o el más reciente: ollama pull qwen2.5:7b

# Luego en .env:
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b
```

## Deployment

The full stack (`qdrant + typesense + redis + api`) runs on a single small VM via
docker-compose — backends are stateful, so this is simpler and cheaper than splitting
the API onto a serverless runtime with three separately-hosted databases.

```bash
# On a fresh Debian/Ubuntu Compute Engine VM:
REPO_URL=https://github.com/<you>/<repo>.git ./deploy/vm-setup.sh
# First run creates .env and stops — edit it, then re-run to build, start and ingest.
```

[`deploy/vm-setup.sh`](deploy/vm-setup.sh) installs Docker, brings the stack up, and
ingests `data/raw/`. Notes:

- The `api` service builds from the [Dockerfile](Dockerfile) and is wired into
  `docker-compose.yml`; service-name env vars (`QDRANT_URL=http://qdrant:6333`, etc.)
  override the localhost defaults.
- Observability uses **Langfuse Cloud** (free tier) — set `LANGFUSE_PUBLIC_KEY` /
  `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` in `.env`. Nothing extra runs on the VM;
  leave the keys blank to disable tracing entirely.
- On a 2GB **e2-small** (~$13/mo) set `EMBEDDING_BACKEND=google` to avoid loading the
  ~2GB local BGE-M3 model. For dev/prod parity with BGE-M3, use an **e2-medium** (~$27/mo).
- Open TCP `8080` in the GCP firewall and set a real `API_KEY` (not `changeme`).

## Key design decisions

1. **Cost is a first-class output.** Every `ask()` result includes `cost.total_usd` and `latency_ms.{retrieval,generation,total}`. `/metrics` exposes p50/p95, cache hit rate, average $/answer. This is the design move that separates the project from generic RAG tutorials.
2. **Semantic cache with Redis.** Cosine-similarity match on the query embedding. Hits return at ~5 ms and cost $0; empirically removes 30-50% of LLM calls in FAQ-style traffic.
3. **Two retrieval backends in parallel.** Qdrant (dense+sparse via Query API) and Typesense (BM25 + auto-embedding with rank fusion). Fused at application layer via RRF, so the comparison `cost/answer · quality` is measurable per backend.
4. **Two embedding models, benchmarked.** Local BGE-M3 (free, on-device, multilingual ES/EN) vs paid alternatives (OpenAI 3-small, Google text-embedding-004). Pricing in [`src/pricing.py`](src/pricing.py).
5. **Provider-agnostic LLM layer.** Switch Gemini ↔ OpenAI ↔ Anthropic ↔ Ollama via one env var. Same chain, same prompt, same eval — only cost and latency change.
6. **Citations are mandatory.** Answers are grounded with `[doc_id:chunk_id]` markers; the system prompt explicitly refuses to answer outside the retrieved context.
7. **Observability is built in, not bolted on.** Langfuse Cloud tracing wired into the LCEL chain; traces captured per query with token counts, retrieval inputs and per-step latency.
8. **Eval in the loop.** RAGAS metrics (faithfulness, answer relevancy, context precision/recall) over a held-out QA set. Uses the same provider as the chain, so eval cost is bounded.
9. **One-command deploy.** Single-stage minimal Dockerfile; the whole stack comes up on one small VM via [`deploy/vm-setup.sh`](deploy/vm-setup.sh). See [Deployment](#deployment).

## Pricing snapshot (May 2026)

Anchor prices used by `src/pricing.py`. Update from provider pages before quoting these to anyone.

| Provider · Model            | Input $ / 1M | Output $ / 1M | Notes                          |
| --------------------------- | ------------ | ------------- | ------------------------------ |
| google · gemini-2.0-flash   | 0.10         | 0.40          | Free tier suffices for dev     |
| google · gemini-2.5-pro     | 1.25         | 10.00         | Heavy reasoning                |
| openai · gpt-4o-mini        | 0.15         | 0.60          | Industry baseline              |
| openai · gpt-4o             | 2.50         | 10.00         | Production quality             |
| anthropic · claude-haiku-4-5 | 1.00        | 5.00          | Strong instruction-follow      |
| anthropic · claude-sonnet-4-6 | 3.00       | 15.00         | Tool-use / agentic             |
| ollama · llama3.1:8b        | 0            | 0             | Local only; GPU amortized      |

For a typical Q (~700 input + ~300 output tokens), $/answer ranges from **$0.00019 (Gemini Flash) to $0.00475 (gpt-4o)**. The semantic cache plus a Gemini Flash baseline gets you to ~$0.0001/answer averaged.

## Running the benchmark

```bash
uv run python -m src.cli benchmark "¿Cuáles son las contribuciones principales de PBScaler?" --runs 3
```

Output (truncated example):

| provider  | model              | p50 ms | in tok | out tok | cost/answer |
| --------- | ------------------ | ------ | ------ | ------- | ----------- |
| google    | gemini-2.0-flash   | 980    | 720    | 285     | $0.000186   |
| openai    | gpt-4o-mini        | 1450   | 720    | 290     | $0.000282   |
| anthropic | claude-haiku-4-5   | 1620   | 720    | 280     | $0.002120   |

This is the table you bring to the interview.

## What this project does NOT do (intentionally)

- No fine-tuning. The RAG is the product.
- No multi-tenant auth. Single-user local + single-VM deploy with API key.
- No fancy UI. CLI + API. Front-end is the consumer's problem.

## Production considerations

This section explains the design choices the way they would be presented in a
system-design interview: with explicit assumptions, trade-offs, and what would
change at scale. It is here so the README reads as engineering, not as a tutorial.

### Target operating point

Assumed traffic for this portfolio service:

- 10k DAU, 5 turns/user/day = **50k turns/day** = ~0.6 QPS average, ~2 QPS peak.
- 800 tokens/turn (500 prompt + 300 answer).
- 1M chunks × 1024-dim float32 embeddings = ~4 GB raw, ~6 GB with HNSW.

At this volume a single Cloud Run instance with min-instances=0 and max-instances=10
is sufficient. Cold start is ~2-3 s because of model load; in production we would
pre-warm via `min-instances=1` (≈$8/mo).

### Latency budget

P95 budget: **2.5 s end-to-end**.

| Stage              | Budget   | Notes                                                    |
| ------------------ | -------- | -------------------------------------------------------- |
| Embedding query    | 80 ms    | BGE-M3 on MPS local; ~50 ms on T4 GPU.                   |
| Qdrant search      | 50 ms    | HNSW, k=8.                                               |
| Typesense search   | 50 ms    | BM25 + auto-embedding fused server-side.                 |
| RRF fusion         | <5 ms    | In-process.                                              |
| LLM generation     | 1.5-2 s  | Gemini 2.0 Flash streaming, ~300 tokens.                 |
| Network + overhead | 100 ms   | TLS, JSON serialization.                                 |

If we miss the budget, the first lever is **semantic cache** (Redis), which
removes the LLM call entirely for similar queries — empirically reduces ~30-50%
of calls on small corpora with repeated FAQ-style queries.

### Caching strategy (cache-aside, semantic)

- **What we cache:** the full `ask()` result (answer + sources + embedding of the question).
- **Lookup:** cosine distance between query embedding and cached entries; hit if
  distance < `SEMANTIC_CACHE_DISTANCE_THRESHOLD` (default 0.15, tuneable).
- **TTL:** 1 h default. Tight enough to not serve stale answers when the corpus
  changes; long enough to amortize bursty traffic.
- **Eviction:** Redis natural LRU + TTL. No active eviction.
- **Production path:** swap the in-process scan for [RedisVL](https://github.com/redis/redis-vl-python)
  with HNSW. The current `O(n)` scan is fine up to ~10k cached entries.

### Consistency model

- **Vector + lexical stores: AP.** Ingesting 50k PDFs is async; the API may answer
  with a slightly stale corpus minutes after a re-index. Acceptable trade-off for
  the throughput gain.
- **Metadata (citations, sessions, usage): CP.** Postgres with read replicas when
  the dashboard fan-out becomes a concern. For now: single instance.

### Failure modes and fallbacks

| Failure                       | Detected by              | Mitigation                                        |
| ----------------------------- | ------------------------ | ------------------------------------------------- |
| LLM provider 5xx / timeout    | tenacity retry + breaker | Fallback to secondary provider (OpenAI -> Gemini) |
| Qdrant unreachable            | client timeout 2 s       | Serve lexical-only result with a warning header   |
| Typesense unreachable         | client timeout 2 s       | Serve vector-only result with a warning header    |
| Embeddings model OOM (MPS)    | exception                | Fall back to CPU device (factory.py)              |
| Redis cache unreachable       | redis exception          | Bypass cache silently; log warning                |
| Empty retrieval (0 docs)      | post-retrieval check     | Return "no context" message; do NOT call the LLM  |

The circuit breaker pattern wraps the LLM call: 5 consecutive failures in 30 s
opens the breaker for 60 s. This mirrors the production pattern used in my OT
internship with the Gemini ReAct agent.

### Observability

Three pillars:

- **Traces:** Langfuse Cloud (free tier), wired via a LangChain callback. Every
  `ask()` produces a trace with retrieval inputs/outputs, embeddings used, LLM
  generation, latency per step, token counts and cost.
- **Metrics:** stdlib logging at INFO, structured JSON in production. Prometheus
  scrape endpoint is a one-line addition with `prometheus-fastapi-instrumentator`.
- **Evaluation:** RAGAS runs in CI on every PR over a golden QA set
  (`data/eval/questions.jsonl`); regression in faithfulness or context precision
  fails the build.

### When to shard

Current setup runs fine up to ~10M chunks single-node. Sharding triggers:

- Vectors exceed RAM (rule of thumb: 1.5x raw size for HNSW).
- p95 retrieval > 200 ms.
- Single tenant exceeds a "noisy neighbour" tier — shard per tenant.

For Qdrant, shard key = `tenant_id`. For Typesense, separate collections per
tenant. Cross-tenant analytics moves to a separate Postgres aggregator.

### What I would do at 100k DAU

Not implemented here, but called out so this README reads as engineering:

1. Move the LLM behind a gateway service (Envoy + dynamic batching) to amortize
   GPU cost; switch from Gemini API to self-hosted vLLM with a fallback to Gemini.
2. Async ingestion via Cloud Tasks + worker pool; current synchronous CLI is the
   demo path.
3. Reranker (cross-encoder) added between hybrid retrieval and generation; raises
   precision by ~5-10 percentage points on Spanish corpora at the cost of ~100 ms.
4. Split embeddings into a separate microservice with its own autoscaling — query
   embedding has very different load shape than corpus ingestion.
5. CDN (Cloudflare) in front of static cited PDFs.

## License

MIT
