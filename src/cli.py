"""CLI entry point. Usage: uv run python -m src.cli <command>"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from src.config import get_settings
from src.generation.chain import ask_recording_cache
from src.ingestion.loader import load_directory
from src.ingestion.splitter import split_documents
from src.metrics import get_metrics
from src.pricing import LLM_PRICING
from src.stores import qdrant_store, typesense_store

app = typer.Typer(help="Cost-aware RAG CLI: ingest, ask, benchmark, eval.")
console = Console()


@app.command()
def ingest(
    data_dir: Path = Path("data/raw"),
    reset: bool = typer.Option(
        True, help="Drop existing collections before indexing (replace, not append)."
    ),
) -> None:
    """Load PDFs from data_dir, split into chunks, index in Qdrant + Typesense."""
    console.log(f"loading PDFs from {data_dir}")
    docs = list(load_directory(data_dir))
    console.log(f"loaded {len(docs)} pages")
    chunks = split_documents(docs)
    console.log(f"split into {len(chunks)} chunks")
    if not chunks:
        # Guard: with --reset this would drop both collections and index nothing,
        # destroying the existing corpus with no replacement.
        console.print(f"[red]No PDF content found in {data_dir}. Aborting.[/red]")
        raise typer.Exit(1)
    if reset:
        console.log("resetting collections (drop before index)")
        qdrant_store.drop_collection()
        typesense_store.drop_collection()
    qdrant_store.index(chunks)
    typesense_store.index(chunks)
    console.log("indexing complete")


@app.command()
def ask(question: str) -> None:
    """Ask a single question; prints answer, sources, cost, latency."""
    result = ask_recording_cache(question)
    console.print(f"[bold]Q:[/bold] {result['question']}")
    console.print(f"[bold]A:[/bold] {result['answer']}\n")

    if result.get("sources"):
        t = Table(title="Sources")
        t.add_column("doc_id")
        t.add_column("chunk_id")
        t.add_column("page")
        for s in result["sources"]:
            t.add_row(str(s["doc_id"]), str(s["chunk_id"]), str(s["page"]))
        console.print(t)

    cost = result.get("cost", {})
    lat = result.get("latency_ms", {})
    panel = Table(show_header=False, title="Cost & latency", title_style="bold")
    panel.add_column("metric")
    panel.add_column("value")
    panel.add_row("provider", str(cost.get("provider", "?")))
    panel.add_row("model", str(cost.get("model", "?")))
    panel.add_row("input tokens", str(cost.get("input_tokens", 0)))
    panel.add_row("output tokens", str(cost.get("output_tokens", 0)))
    panel.add_row("cost (USD)", f"${cost.get('total_usd', 0):.6f}")
    panel.add_row("retrieval (ms)", str(lat.get("retrieval", "?")))
    panel.add_row("generation (ms)", str(lat.get("generation", "?")))
    panel.add_row("total (ms)", str(lat.get("total", "?")))
    panel.add_row("cache hit", str(result.get("cache_hit", False)))
    console.print(panel)


@app.command()
def benchmark(
    question: str = typer.Argument(..., help="Question to run against all configured combos."),
    runs: int = typer.Option(3, help="Number of warm runs per combo (after 1 warmup)."),
    out_path: Path = typer.Option(Path("eval_results/benchmark.md")),
) -> None:
    """Run the same question across every (provider, model) for which a key is set.

    Output: a markdown table with latency p50, input/output tokens, USD cost.
    """
    settings = get_settings()
    available: list[tuple[str, str]] = []

    if settings.groq_api_key:
        available.append(("groq", settings.groq_model))
    if settings.google_api_key:
        available.append(("google", "gemini-2.0-flash"))
    if settings.openai_api_key:
        available.append(("openai", "gpt-4o-mini"))
    if settings.anthropic_api_key:
        available.append(("anthropic", "claude-haiku-4-5"))

    # Ollama: opt-in via reachability check on the configured base URL.
    try:
        import httpx

        if httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=1.0).status_code == 200:
            available.append(("ollama", settings.ollama_model))
    except Exception:  # noqa: BLE001 - Ollama unreachable just means it is not benchmarked
        pass

    if not available:
        console.print("[red]No provider keys set. Configure .env first.[/red]")
        raise typer.Exit(1)

    # Disable the semantic cache for the benchmark: it matches on embedding
    # similarity, so a per-run suffix does NOT bust it — every run would return
    # the warmup's cached answer and the table would measure cache-hit latency
    # instead of real per-provider LLM latency and cost.
    os.environ["SEMANTIC_CACHE_ENABLED"] = "false"

    rows: list[dict] = []
    for provider, model in available:
        os.environ["LLM_PROVIDER"] = provider
        get_settings.cache_clear()

        try:
            # 1 warmup (excludes model load / connection setup from the measurement)
            ask_recording_cache(question)

            latencies = []
            costs = []
            input_tok = output_tok = 0
            for _ in range(runs):
                t0 = time.perf_counter()
                r = ask_recording_cache(question)
                latencies.append((time.perf_counter() - t0) * 1000)
                c = r.get("cost", {})
                costs.append(c.get("total_usd", 0.0))
                input_tok = c.get("input_tokens", input_tok)
                output_tok = c.get("output_tokens", output_tok)
        except Exception as exc:  # noqa: BLE001 - one bad provider must not abort the run
            console.print(f"[yellow]skipping {provider}/{model}: {exc}[/yellow]")
            continue

        latencies.sort()
        p50 = latencies[len(latencies) // 2]
        avg_cost = sum(costs) / len(costs)
        rows.append(
            {
                "provider": provider,
                "model": model,
                "p50_ms": round(p50, 1),
                "input_tokens": input_tok,
                "output_tokens": output_tok,
                "cost_usd": round(avg_cost, 8),
                "price_input_per_1m": LLM_PRICING.get((provider, model), (0, 0))[0],
                "price_output_per_1m": LLM_PRICING.get((provider, model), (0, 0))[1],
            }
        )

    if not rows:
        console.print("[red]No provider produced results — see skip messages above.[/red]")
        raise typer.Exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    md = ["# Benchmark", "", f"Question: `{question}`", "", f"Runs per combo: {runs}", ""]
    md.append("| provider | model | p50 ms | in tok | out tok | cost/answer | in $/1M | out $/1M |")
    md.append("|----------|-------|--------|--------|---------|-------------|---------|----------|")
    for r in rows:
        md.append(
            f"| {r['provider']} | {r['model']} | {r['p50_ms']} | {r['input_tokens']} | "
            f"{r['output_tokens']} | ${r['cost_usd']:.6f} | "
            f"${r['price_input_per_1m']} | ${r['price_output_per_1m']} |"
        )
    out_path.write_text("\n".join(md))
    console.print(f"[green]wrote {out_path}[/green]")
    for line in md:
        console.print(line)


@app.command(name="eval")
def eval_cmd(
    qa_path: Path = Path("data/eval/questions.jsonl"),
    out_path: Path = Path("eval_results/last_run.json"),
) -> None:
    """Run RAGAS evaluation against a JSONL QA set."""
    from src.evaluation.ragas_eval import run_eval

    scores = run_eval(qa_path, out_path)
    console.print(scores)


@app.command()
def stats() -> None:
    """Print aggregate metrics (in-memory; resets per CLI invocation)."""
    console.print(json.dumps(get_metrics().snapshot(), indent=2))


@app.command()
def config() -> None:
    """Print current configuration."""
    console.print(get_settings().model_dump())


if __name__ == "__main__":
    app()
