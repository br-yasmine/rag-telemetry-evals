"""Retrieval metrics, checked against values computed by hand."""

import math

import pytest

from ragdocs.evaluate import (
    first_relevant_rank,
    mean_metrics,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    question_metrics,
    recall_at_k,
)

# Ranked page ids of retrieved chunks; one page can appear several times.
RANKED = ["a", "b", "rel1", "rel1", "c", "rel2", "d", "e", "f", "g"]
REL = {"rel1", "rel2"}


def test_first_relevant_rank_is_one_based():
    assert first_relevant_rank(RANKED, REL) == 3
    assert first_relevant_rank(["x", "y"], REL) is None


def test_recall_counts_pages_not_chunks():
    assert recall_at_k(RANKED, REL, 2) == 0.0
    assert recall_at_k(RANKED, REL, 5) == 0.5      # rel1 twice still counts once
    assert recall_at_k(RANKED, REL, 6) == 1.0


def test_mrr():
    assert mrr_at_k(RANKED, REL, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(RANKED, REL, 2) == 0.0          # first hit is outside the cut-off


def test_ndcg_ignores_repeated_chunks_of_the_same_page():
    # Gains at ranks 3 (rel1) and 6 (rel2); the second rel1 chunk at rank 4 earns nothing.
    dcg = 1 / math.log2(4) + 1 / math.log2(7)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(RANKED, REL, 10) == pytest.approx(dcg / ideal)
    # Only one relevant page fits in the top 5, but the ideal still assumes 2.
    assert ndcg_at_k(RANKED, REL, 5) == pytest.approx((1 / math.log2(4)) / ideal)


def test_perfect_ranking_scores_one():
    ranked = ["rel1", "rel2", "x", "y", "z"]
    m = question_metrics(ranked, REL, ks=(5,))
    assert m["recall@5"] == m["mrr@5"] == m["ndcg@5"] == 1.0
    assert m["precision@5"] == pytest.approx(2 / 5)


def test_ndcg_ideal_is_capped_at_k():
    # 3 relevant pages but k = 1: a relevant page at rank 1 is already perfect.
    assert ndcg_at_k(["r1", "x"], {"r1", "r2", "r3"}, 1) == 1.0


def test_precision_counts_chunks_and_divides_by_k():
    assert precision_at_k(RANKED, REL, 5) == pytest.approx(2 / 5)
    assert precision_at_k(["x"], REL, 5) == 0.0     # fewer hits than k still divides by k


def test_undefined_without_relevant_pages():
    with pytest.raises(ValueError):
        recall_at_k(RANKED, set(), 5)
    with pytest.raises(ValueError):
        ndcg_at_k(RANKED, set(), 5)


def test_mean_metrics_averages_per_question():
    rows = [{"recall@5": 1.0, "mrr@5": 0.5}, {"recall@5": 0.0, "mrr@5": 0.0}]
    assert mean_metrics(rows) == {"recall@5": 0.5, "mrr@5": 0.25}
    assert mean_metrics([]) == {}
