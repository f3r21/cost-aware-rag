# Cost-aware RAG · LangChain + Qdrant + Typesense

[![CI](https://github.com/f3r21/cost-aware-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/f3r21/cost-aware-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

A retrieval-augmented generation (RAG) pipeline over a PDF corpus, built around one
question: **how much does each answer cost, and how long does it take?**

Every answer comes back with inline citations, input/output token counts, USD cost, and a
per-stage latency breakdown. A `benchmark` command runs the same question against every
configured LLM provider and writes a comparable cost and latency table.

- **Hybrid retrieval:** dense vectors in Qdrant plus BM25 keyword search in Typesense, fused in
  the application with Reciprocal Rank Fusion (RRF).
- **Provider-agnostic generation:** Groq, OpenAI, Gemini, Anthropic or a local Ollama model,
  switched with one env var. The chain and prompt stay the same.
- **Cost tracking built in:** a per-answer cost from a [pricing table](src/pricing.py), plus aggregate
  p50/p95 latency, cache hit rate and average $/answer at `/metrics`.
- **Semantic cache:** Redis-backed, keyed on query-embedding cosine distance.
- **Tracing:** optional Langfuse Cloud traces with token counts and step latency.

> **Live demo: retired.** The stack used to run on a single cloud VM. That VM is shut down
> to avoid idle cost, so there is no hosted demo. The screenshots below come from a real
> run, and you can run the whole thing locally for $0 (see [Quickstart](#quickstart-zero-cost)).

## Demo

One `ask` call: a grounded answer with `[doc_id:chunk_id]` citations, the retrieved sources,
and the cost and latency panel. (The question is in Spanish, and the system prompt answers in the question's language.)

![CLI ask with cost and latency panel](docs/img/cli-ask.png)

The same kind of call traced in Langfuse Cloud, with token usage and latency per step:

![Langfuse trace](docs/img/langfuse-trace.png)

## Architecture

```
                 PDFs (data/raw/)
                        |
              Ingestion: PyPDF loader +
           recursive splitter (1000 / 200)
                        |
          +-------------+--------------+
          |                            |
          v                            v
   Embeddings (BGE-M3,          Typesense collection
   local; or OpenAI/Google)     (keyword / BM25 only)
          |
          v
   Qdrant collection
   (dense vectors, cosine)

  Query time:
                 FastAPI /ask  or  CLI ask
                        |
                Redis semantic cache --hit--> cached answer ($0)
                        | miss
          +-------------+--------------+
          v                            v
   Qdrant dense top-8          Typesense BM25 top-8
          +-------------+--------------+
                        v
           Reciprocal Rank Fusion (k=60) -> top 6 chunks
                        v
       LangChain prompt | chat model (Groq / OpenAI / Gemini /
                        |             Anthropic / Ollama)
                        v
     answer + citations + tokens + USD cost + latency
     (optional Langfuse trace, in-process /metrics)
```

Code map:

| Path | Role |
| --- | --- |
| [`src/ingestion/`](src/ingestion) | PDF loading (unreadable files are skipped) and chunking |
| [`src/stores/`](src/stores) | Qdrant (dense) and Typesense (BM25) index and search |
| [`src/retrieval/hybrid.py`](src/retrieval/hybrid.py) | RRF fusion of both result lists |
| [`src/generation/`](src/generation) | LLM factory and the grounded-answer chain |
| [`src/pricing.py`](src/pricing.py) | USD per 1M tokens per (provider, model) |
| [`src/metrics.py`](src/metrics.py) | In-process counters and p50/p95 latency |
| [`src/cache.py`](src/cache.py) | Redis semantic cache |
| [`src/api/main.py`](src/api/main.py) | FastAPI: `/ask`, `/metrics`, `/health` |
| [`src/cli.py`](src/cli.py) | `ingest`, `ask`, `benchmark`, `eval`, `stats`, `config` |

## Stack

- Python 3.12, [uv](https://docs.astral.sh/uv/) with a committed `uv.lock`
- LangChain (LCEL chain), FastAPI, Typer CLI
- Qdrant 1.12 and Typesense 28 (Docker images pinned in `docker-compose.yml`), Redis 7.4
- Embeddings: `BAAI/bge-m3` locally (MPS, CUDA or CPU, picked automatically). OpenAI
  `text-embedding-3-small` and Google `text-embedding-004` are optional alternatives.
- LLMs: Groq (default), OpenAI, Gemini, Anthropic, Ollama
- Langfuse Cloud for tracing (optional), RAGAS for evaluation
- pytest + ruff, run in GitHub Actions

## Quickstart (zero cost)

Requirements: Docker, [uv](https://docs.astral.sh/uv/), and a few PDFs of your own. The corpus
used for the screenshots and benchmark is not distributed with this repo.

```bash
git clone https://github.com/f3r21/cost-aware-rag.git
cd cost-aware-rag

# 1. Configure. Pick ONE of the two free LLM options below.
cp .env.example .env
#   a) Groq (hosted, free tier, no card): create a key at https://console.groq.com/keys
#      and set GROQ_API_KEY=... in .env (LLM_PROVIDER=groq is the default).
#   b) Fully local with Ollama, no keys at all:
#        ollama pull llama3.1:8b
#      then set LLM_PROVIDER=ollama in .env.
# Leave the Langfuse keys blank to disable tracing.

# 2. Start the backing services (Qdrant, Typesense, Redis)
docker compose up -d qdrant typesense redis

# 3. Install Python dependencies
uv sync

# 4. Add PDFs and ingest them (embeds into Qdrant, indexes into Typesense)
cp ~/path/to/papers/*.pdf data/raw/
uv run python -m src.cli ingest

# 5. Ask a question
uv run python -m src.cli ask "What are the main contributions of the paper?"

# 6. Or run the API (X-API-Key header must match API_KEY in .env)
uv run uvicorn src.api.main:app --port 8080
curl -s -X POST localhost:8080/ask -H "X-API-Key: changeme" \
  -H "Content-Type: application/json" -d '{"question": "..."}'
```

The first `ingest` downloads the BGE-M3 embedding model (about 2.3 GB) from Hugging Face.
After that, embeddings run locally at no cost. The `Makefile` has shortcuts (`make up`,
`make ingest`, `make ask Q="..."`, `make api`, `make test`, `make lint`).

### Cost per component (default setup)

| Component | Default | Cost | Alternatives |
| --- | --- | --- | --- |
| LLM | Groq `llama-3.3-70b-versatile` (free tier) or Ollama local | $0 | OpenAI `gpt-4o-mini`, Gemini `gemini-2.0-flash`, Anthropic `claude-haiku-4-5` |
| Embeddings | BGE-M3, local | $0 | OpenAI `text-embedding-3-small`, Google `text-embedding-004` |
| Vector DB | Qdrant in Docker | $0 | Qdrant Cloud |
| Keyword search | Typesense in Docker | $0 | Typesense Cloud |
| Cache | Redis in Docker | $0 | Managed Redis |
| Tracing | Langfuse Cloud free tier, or off | $0 | Self-hosted Langfuse |

The Groq free tier is rate-limited. Its token prices still appear in the cost column so the numbers
reflect what paid usage would cost.

## Benchmark

`benchmark` runs one question against every provider that has a key set (and against Ollama if it
is reachable). Each provider gets one warm-up call and then N timed runs. The semantic cache
is disabled during the benchmark, so every run is a real LLM call.

The only measured result in this repo is [`eval_results/benchmark.md`](eval_results/benchmark.md):

- **Scope:** **1 question** (Spanish: *"¿Cuáles son las principales estrategias de autoescalado
  horizontal para microservicios?"*, i.e. "What are the main horizontal autoscaling strategies for
  microservices?"), **3 timed runs** after 1 warm-up, **2 providers**.
- **Corpus:** 69 PDFs on Kubernetes microservice autoscaling, 6,452 chunks.
- **Hardware:** Groq is hosted, so its latency includes the network round trip. Ollama ran locally on
  an Apple M2 laptop.

| provider | model | p50 ms | in tok | out tok | cost/answer | in $/1M | out $/1M |
|----------|-------|--------|--------|---------|-------------|---------|----------|
| groq | llama-3.3-70b-versatile | 1426.2 | 1676 | 279 | $0.001232 | $0.59 | $0.79 |
| ollama | llama3.1:8b | 26267.6 | 1656 | 429 | $0.000000 | $0.0 | $0.0 |

On this question, the hosted 70B model returned in ~1.4 s against ~26 s for the local 8B model
(about 18× faster), at about $0.0012 per answer versus $0. Treat it as a single
data point, not a general latency or quality comparison. It measures neither answer quality nor
throughput under load, and it doesn't vary the question.

Note on the columns: `in tok` and `out tok` come from the **last** timed run, while `cost/answer` is the
**mean** over all runs. Output length varies between runs, so the cost doesn't exactly equal
the token columns times the prices.

### Reproduce it

```bash
# Set a key for each hosted provider you want to compare (GROQ_API_KEY, OPENAI_API_KEY, ...)
# and/or run `ollama serve` with OLLAMA_MODEL pulled. Ingest your corpus first.
uv run python -m src.cli benchmark "Your question here" --runs 3
# Writes eval_results/benchmark.md and prints the table.
```

Hosted providers use fixed models: Groq uses `GROQ_MODEL`, Google `gemini-2.0-flash`, OpenAI
`gpt-4o-mini`, Anthropic `claude-haiku-4-5`, and Ollama uses `OLLAMA_MODEL`. Your numbers will differ
with the corpus, the question, the network and the hardware.

## Pricing table

Cost is computed from anchor prices in [`src/pricing.py`](src/pricing.py) (last updated
2026-05-16). Provider prices change, so check them before quoting any figure.

| Provider · model | Input $/1M | Output $/1M |
| --- | --- | --- |
| groq · llama-3.3-70b-versatile | 0.59 | 0.79 |
| groq · llama-3.1-8b-instant | 0.05 | 0.08 |
| google · gemini-2.0-flash | 0.10 | 0.40 |
| google · gemini-2.5-pro | 1.25 | 10.00 |
| openai · gpt-4o-mini | 0.15 | 0.60 |
| openai · gpt-4o | 2.50 | 10.00 |
| anthropic · claude-haiku-4-5 | 1.00 | 5.00 |
| anthropic · claude-sonnet-4-6 | 3.00 | 15.00 |
| ollama · any local model | 0 | 0 |

A (provider, model) pair missing from the table is reported as $0. Local-model cost excludes
hardware and electricity.

## Evaluation

`uv run python -m src.cli eval` runs RAGAS (faithfulness, answer relevancy, context precision,
context recall) over [`data/eval/questions.jsonl`](data/eval/questions.jsonl), using the configured
LLM as the judge. The bundled set is a 3-question placeholder **with no ground-truth answers**, so
context recall is not meaningful. No RAGAS scores are published here.

## Testing

```bash
uv sync --extra dev
uv run pytest -q   # unit tests: no network, API keys or running services needed
make lint          # ruff check + ruff format --check
```

The tests cover cost calculation, metrics aggregation (p50/p95, hit rate, window), RRF fusion,
and settings loading and validation. CI runs lint and tests on every push and pull request.
Retrieval and generation against live services are not covered by automated tests.

## Deployment

The full stack (`qdrant + typesense + redis + api`) runs on one VM with docker-compose.
[`deploy/vm-setup.sh`](deploy/vm-setup.sh) installs Docker, builds the stack and ingests
`data/raw/`. On a fresh Debian or Ubuntu VM:

```bash
git clone https://github.com/f3r21/cost-aware-rag.git && cd cost-aware-rag
./deploy/vm-setup.sh   # first run creates .env and stops; edit it, then run again
```

- The `api` service builds from the [Dockerfile](Dockerfile). Compose overrides the service URLs
  (`QDRANT_URL=http://qdrant:6333`, etc.).
- Local BGE-M3 needs about 2.3 GB of RAM, so use a VM with at least 4 GB, or set
  `EMBEDDING_BACKEND=google` on a smaller one.
- Set a real `API_KEY` (not `changeme`) before you open port 8080.

## Limitations

- **Small benchmark:** one question and two providers (see above). No quality metric is reported.
- **Evaluation set is a placeholder:** 3 questions without ground truth.
- **Metrics live in memory:** `/metrics` resets on restart and covers a single process only.
- **Semantic cache does a linear scan** over all cached embeddings (fine for small caches). If Redis is
  unreachable while the cache is enabled, the request fails. It does not bypass the cache.
- **No resilience layer:** there are no retries, no circuit breaker and no provider fallback. If Qdrant
  fails, the request fails. A missing Typesense collection degrades to vector-only results.
- **Prompt language:** the system prompt is written in Spanish and tells the model to answer in the question's language.
- **Auth** is a single shared API key. There is no multi-tenancy, no rate limiting and no UI.
- Qdrant is used in dense-only mode, and Typesense is keyword-only. Fusion happens in the application,
  not inside either engine.

## Design notes (not implemented)

These notes show how the design would evolve. **None of this is built or measured in this repo.**

- **Assumed operating point for sizing:** 10k DAU × 5 turns per day ≈ 50k turns per day (~0.6 QPS on average).
  At the benchmarked ~$0.0012 per answer (Groq Llama 3.3 70B, ~1.7k prompt tokens), that is about
  $60 per day before any cache hits. Cache hit rate, prompt size (top-k chunks) and model choice are
  the main cost levers.
- **Latency target:** p95 ≤ 2.5 s end to end. Generation dominates (see the latency
  panel above). Retrieval took ~170 ms in the screenshot run.
- **Resilience:** add timeouts and retries with a circuit breaker around the LLM call, a fallback to a
  secondary provider, serving single-backend results when one store is down, and skipping the LLM
  when retrieval returns nothing.
- **Cache at scale:** replace the linear scan with a vector index in Redis (e.g. RedisVL with HNSW),
  and tune the distance threshold on real traffic.
- **Quality:** a labelled evaluation set with ground truth, RAGAS in CI as a regression gate, and a
  cross-encoder reranker (`USE_RERANKER` is a placeholder setting and is not wired in yet).
- **Scale-out:** async ingestion workers, a separate embedding service, per-tenant collections or
  shard keys, and Prometheus or OpenTelemetry instead of in-process metrics.

## License

[MIT](LICENSE)
