
import pytest

from labs.week_05.lab03_boundary_chunking import (
    get_chunk_ranges,
)


def test_sentence_boundary():

    text = "One two three. Four five six."

    result = get_chunk_ranges(
        text, 4, "sentence"
    )

    assert result == [(0, 3), (3, 6)]


def test_paragraph_boundary():

    text = "One two three\n\nFour five six"

    result = get_chunk_ranges(
        text, 4, "recursive"
    )

    assert result == [(0, 3), (3, 6)]


def test_oversized_sentence():

    text = "One two three four five six seven eight nine."

    result = get_chunk_ranges(
        text, 4, "sentence"
    )

    assert result == [
        (0, 4),
        (4, 8),
        (8, 9)
    ]


@pytest.mark.parametrize(
    "strategy",
    ["recursive", "sentence"]
)
def test_no_word_loss(strategy):

    text = "One two three. Four five six. Seven eight."

    result = get_chunk_ranges(
        text, 4, strategy
    )

    positions = [
        i for start, end in result
        for i in range(start, end)
    ]

    assert positions == list(range(8))


def test_invalid_chunk_size():

    with pytest.raises(ValueError):
        get_chunk_ranges(
            "Example document", 0, "recursive"
        )


def test_empty_document():

    assert get_chunk_ranges(
        "", 35, "recursive"
    ) == []
