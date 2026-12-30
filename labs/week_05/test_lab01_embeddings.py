import numpy as np
import pytest

from lab01_embeddings import cosine_similarity


def test_same_direction():
    a = np.array([1.0, 0.0])
    b = np.array([2.0, 0.0])

    assert cosine_similarity(a, b) == pytest.approx(1.0)


def test_orthogonal_vectors():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])

    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_opposite_direction():
    a = np.array([1.0, 0.0])
    b = np.array([-1.0, 0.0])

    assert cosine_similarity(a, b) == pytest.approx(-1.0)


def test_zero_vector():
    a = np.array([0.0, 0.0])
    b = np.array([1.0, 0.0])

    with pytest.raises(ValueError):
        cosine_similarity(a, b)