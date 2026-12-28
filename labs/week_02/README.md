# Week 2 — Lab 1A: miniature BPE tokenizer

Run from the repository root:

```bash
.venv/bin/python labs/week_02/01a_bpe_tokenizer.py
.venv/bin/python -m pytest labs/week_02/test_01a_bpe_tokenizer.py -q
```

The demonstration learns ten merges, or stops early if no adjacent pairs remain. It prints the weighted corpus after each merge, the pair counts used to select it (in descending frequency and lexicographic tie order), and the updated vocabulary. Each count includes every adjacent occurrence multiplied by the word's frequency. Merge occurrences are applied left to right without overlap. For example, the initial `('e', 's')` and `('s', 't')` both occur nine times; lexicographic order selects `('e', 's')` first.

`count_pairs` gathers the statistics, `order_pairs` makes the choice reproducible, and `merge_pair` applies a rule. `BPETokenizer.train` starts with individual characters plus a reserved `<unk>` token, records merge rules in order, and assigns IDs in vocabulary insertion order. `encode` starts a new word as characters and applies those same rules in order. Each unseen character becomes `<unk>`; its identity cannot be recovered. `tokens_to_ids` maps any unrecognized token to the unknown ID, while `ids_to_tokens` raises `KeyError` for an invalid ID.

A Transformer receives token IDs as indices into an embedding table; its output layer can likewise predict vocabulary IDs. Tokenization is preprocessing, not a Transformer layer. A real model must use the exact vocabulary and merge rules with which it was trained; IDs from this lab are not compatible with an existing model.

This is deliberately small: it handles one string as a sequence of Unicode characters, with no normalization, pre-tokenization, word-boundary markers, byte fallback, special model tokens beyond `<unk>`, batching, padding, or persistence. Spaces and punctuation unseen in training become unknown. It is not optimized for large corpora and does not reproduce production tokenizer behavior. No tokenizer library is used.
