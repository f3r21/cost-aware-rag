import pytest
from langchain_core.documents import Document

from src.retrieval.hybrid import reciprocal_rank_fusion


def _doc(doc_id: str, chunk_id: int, retriever: str = "") -> Document:
    return Document(
        page_content=f"{doc_id}-{chunk_id}",
        metadata={"doc_id": doc_id, "chunk_id": chunk_id, "retriever": retriever},
    )


def _keys(fused: list[tuple[Document, float]]) -> list[str]:
    return [f"{d.metadata['doc_id']}:{d.metadata['chunk_id']}" for d, _ in fused]


def test_single_list_scores_follow_rrf_formula():
    fused = reciprocal_rank_fusion([[_doc("a", 1), _doc("b", 2)]], k=60)
    assert _keys(fused) == ["a:1", "b:2"]
    assert fused[0][1] == pytest.approx(1 / 61)
    assert fused[1][1] == pytest.approx(1 / 62)


def test_doc_in_both_lists_sums_scores_and_ranks_first():
    vector = [_doc("a", 1), _doc("shared", 7)]
    lexical = [_doc("b", 3), _doc("shared", 7)]
    fused = reciprocal_rank_fusion([vector, lexical], k=60)
    assert _keys(fused)[0] == "shared:7"
    assert fused[0][1] == pytest.approx(2 / 62)


def test_duplicates_are_merged_by_doc_and_chunk_id():
    vector = [_doc("a", 1, retriever="qdrant")]
    lexical = [_doc("a", 1, retriever="typesense"), _doc("a", 2, retriever="typesense")]
    fused = reciprocal_rank_fusion([vector, lexical], k=60)
    assert _keys(fused) == ["a:1", "a:2"]
    # The first occurrence of a document is the one kept.
    assert fused[0][0].metadata["retriever"] == "qdrant"


def test_same_chunk_id_in_different_docs_is_not_merged():
    fused = reciprocal_rank_fusion([[_doc("a", 1)], [_doc("b", 1)]], k=60)
    assert sorted(_keys(fused)) == ["a:1", "b:1"]


def test_results_sorted_by_score_descending():
    vector = [_doc("x", 1), _doc("y", 1), _doc("z", 1)]
    lexical = [_doc("z", 1), _doc("y", 1)]
    fused = reciprocal_rank_fusion([vector, lexical], k=60)
    scores = [score for _, score in fused]
    assert scores == sorted(scores, reverse=True)
    assert _keys(fused) == ["z:1", "y:1", "x:1"]


def test_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_smaller_k_increases_weight_of_top_ranks():
    ranked = [[_doc("a", 1), _doc("b", 1)]]
    gap_small_k = (lambda f: f[0][1] - f[1][1])(reciprocal_rank_fusion(ranked, k=1))
    gap_large_k = (lambda f: f[0][1] - f[1][1])(reciprocal_rank_fusion(ranked, k=60))
    assert gap_small_k > gap_large_k
