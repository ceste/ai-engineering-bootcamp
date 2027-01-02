import numpy as np
import pytest

from labs.week_06.lab01_sentence_embeddings import (
    contrastive_loss,
)


def test_probability_sum():

    probabilities, _ = contrastive_loss(
        [0.8, 0.6, 0.0],
        positive_index=0,
    )

    assert probabilities.sum() == pytest.approx(1.0)


def test_positive_has_highest_probability():

    probabilities, _ = contrastive_loss(
        [0.8, 0.6, 0.0],
        positive_index=0,
    )

    assert np.argmax(probabilities) == 0


def test_improved_separation_reduces_loss():

    _, before = contrastive_loss(
        [0.8, 0.6, 0.0],
        positive_index=0,
    )

    _, improved = contrastive_loss(
        [0.95, 0.2, 0.0],
        positive_index=0,
    )

    assert improved < before


def test_equal_similarities():

    probabilities, loss = contrastive_loss(
        [0.8, 0.8, 0.8],
        positive_index=0,
    )

    assert probabilities == pytest.approx(
        [1 / 3, 1 / 3, 1 / 3]
    )

    assert loss == pytest.approx(np.log(3))


def test_invalid_temperature():

    with pytest.raises(ValueError):

        contrastive_loss(
            [0.8, 0.6],
            positive_index=0,
            temperature=0,
        )


def test_numerical_stability():

    probabilities, loss = contrastive_loss(
        [1.0, -1.0, 0.0],
        positive_index=0,
        temperature=0.001,
    )

    assert np.isfinite(probabilities).all()
    assert np.isfinite(loss)