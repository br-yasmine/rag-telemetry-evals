"""Exact vector search."""

import numpy as np
import pytest

from ragdocs.retrieve import top_k_exact


def test_exact_search_finds_the_best_match_behind_many_identical_vectors():
    # Regression: approximate search got stuck in thousands of identical navigation chunks.
    vectors = np.tile(np.array([[0.6, 0.8]], dtype=np.float32), (5000, 1))
    vectors[4321] = [1.0, 0.0]
    order, scores = top_k_exact(vectors, np.array([1.0, 0.0], dtype=np.float32), 3)
    assert order.tolist() == [4321, 0, 1]                # ties keep their stored order
    assert scores[0] == pytest.approx(1.0)
