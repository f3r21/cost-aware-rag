"""RAGAS evaluation harness over a held-out QA set.

Uses the project's configured LLM and embeddings (default: Gemini free tier +
local BGE-M3) as the RAGAS judge so the eval also costs $0.
"""

import json
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from src.embeddings.factory import get_embeddings
from src.generation.chain import ask
from src.generation.llm import get_llm
from src.retrieval.hybrid import retrieve

DEFAULT_METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]


def run_eval(qa_path: Path, out_path: Path) -> dict:
    """Evaluate over a JSONL file with {question, ground_truth} per line."""
    rows = []
    with qa_path.open() as f:
        for line in f:
            item = json.loads(line)
            q = item["question"]
            docs = retrieve(q)
            result = ask(q)
            rows.append(
                {
                    "question": q,
                    "answer": result["answer"],
                    "contexts": [d.page_content for d in docs],
                    "ground_truth": item.get("ground_truth", ""),
                }
            )
    dataset = Dataset.from_list(rows)
    judge_llm = LangchainLLMWrapper(get_llm(temperature=0.0))
    judge_emb = LangchainEmbeddingsWrapper(get_embeddings())
    scores = evaluate(dataset, metrics=DEFAULT_METRICS, llm=judge_llm, embeddings=judge_emb)
    out_path.write_text(json.dumps(scores.scores, indent=2))
    return scores.scores
