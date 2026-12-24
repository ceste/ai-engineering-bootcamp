"""Behavior checks for the educational BPE tokenizer."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("bpe_lab", Path(__file__).with_name("01a_bpe_tokenizer.py"))
bpe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bpe)


def test_weighted_pair_frequencies_include_repeated_pairs():
    counts = bpe.count_pairs({tuple("aaa"): 2, tuple("ab"): 3})
    assert counts == {("a", "a"): 4, ("a", "b"): 3}
    counts = bpe.count_pairs({tuple(word): count for word, count in bpe.CORPUS.items()})
    assert counts[("e", "s")] == 9
    assert counts[("l", "o")] == 7
    assert counts[("s", "t")] == 9


def test_pair_order_breaks_frequency_ties_lexicographically():
    counts = {("z", "a"): 3, ("a", "z"): 3, ("x", "y"): 4}
    assert bpe.order_pairs(counts) == [(("x", "y"), 4), (("a", "z"), 3), (("z", "a"), 3)]


def test_training_is_deterministic_and_resets():
    tokenizer = bpe.BPETokenizer()
    tokenizer.train(bpe.CORPUS, 3, verbose=False)
    assert tokenizer.merges == [("e", "s"), ("es", "t"), ("l", "o")]
    ids = tokenizer.token_to_id.copy()
    tokenizer.train(dict(reversed(list(bpe.CORPUS.items()))), 3, verbose=False)
    assert tokenizer.merges == [("e", "s"), ("es", "t"), ("l", "o")]
    assert tokenizer.token_to_id == ids


def test_encoding_unknowns_and_id_round_trip():
    tokenizer = bpe.BPETokenizer()
    tokenizer.train(bpe.CORPUS, 3, verbose=False)
    tokens = tokenizer.encode("lowest!")
    assert tokens == ["lo", "w", "est", "<unk>"]
    assert tokenizer.ids_to_tokens(tokenizer.tokens_to_ids(tokens)) == tokens
    assert tokenizer.tokens_to_ids(["missing"]) == [tokenizer.token_to_id["<unk>"]]
    with pytest.raises(KeyError):
        tokenizer.ids_to_tokens([-1])


def test_merge_is_left_to_right_and_non_overlapping():
    assert bpe.merge_pair(tuple("aaa"), ("a", "a")) == ("aa", "a")
