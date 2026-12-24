
"""Lab 1A: Learn a miniature BPE tokenizer from word frequencies."""

from collections import Counter

CORPUS = {
    "low": 5,
    "lower": 2,
    "newest": 6,
    "widest": 3,
    # "lowest": 6,
}

UNKNOWN = "<unk>"


def count_pairs(
    words: dict[tuple[str, ...], int]
) -> Counter:
    """Count adjacent token pairs, weighted by word frequency."""

    counts = Counter()

    for tokens, frequency in words.items():
        for pair in zip(tokens, tokens[1:]):
            counts[pair] += frequency

    return counts


def order_pairs(
    counts: Counter,
) -> list[tuple[tuple[str, str], int]]:
    """Rank pairs by frequency, breaking ties alphabetically."""

    return sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0]),
    )


def merge_pair(
    tokens: tuple[str, ...],
    pair: tuple[str, str],
) -> tuple[str, ...]:
    """Merge adjacent matching tokens from left to right."""

    merged = []
    index = 0

    while index < len(tokens):

        if tuple(tokens[index:index + 2]) == pair:
            merged.append(pair[0] + pair[1])
            index += 2

        else:
            merged.append(tokens[index])
            index += 1

    return tuple(merged)


class BPETokenizer:
    """Learn reusable subwords and assign token IDs."""

    def __init__(self) -> None:

        self.merges: list[tuple[str, str]] = []

        self.token_to_id: dict[str, int] = {}

        self.id_to_token: dict[int, str] = {}

        self.characters: set[str] = set()

    def train(
        self,
        corpus: dict[str, int],
        num_merges: int,
        verbose: bool = True,
    ) -> None:
        """Build vocabulary and learn BPE merge rules."""

        if num_merges < 0 or any(
            not word or type(count) is not int or count <= 0
            for word, count in corpus.items()
        ):
            raise ValueError(
                "Words must be nonempty, counts positive "
                "integers, and merges nonnegative."
            )

        # Initialize character-level vocabulary
        self.characters = set("".join(corpus))

        vocabulary = [UNKNOWN] + sorted(self.characters)

        self.merges = []

        # Split each word into individual characters
        words = {
            tuple(word): count
            for word, count in corpus.items()
        }

        if verbose:
            print("Training corpus:", corpus)
            print("Initial vocabulary:", vocabulary)
            print("Initial vocabulary size:", len(vocabulary))

        # BPE training loop
        for iteration in range(1, num_merges + 1):

            # Step 1: Count and rank adjacent pairs
            ranked = order_pairs(count_pairs(words))

            if not ranked:
                break

            # Step 2: Select the most frequent pair
            pair, frequency = ranked[0]

            if verbose:
                print(f"\n{'=' * 60}")
                print(f"Iteration {iteration}")
                print(f"{'=' * 60}")

                print("\n1. Corpus BEFORE merge:")

                for tokens, count in words.items():
                    print(f"   {list(tokens)}: {count}")

                print("\n2. Pair frequencies:")

                for token_pair, count in ranked:
                    print(f"   {token_pair}: {count}")

                print("\n3. Selected merge:")
                print(f"   {pair}, frequency: {frequency}")

            # Step 3: Save the merge rule
            self.merges.append(pair)

            # Step 4: Add the new token to vocabulary
            token = "".join(pair)

            if token not in vocabulary:
                vocabulary.append(token)

            # Step 5: Apply the selected merge to the corpus
            updated = Counter()

            for tokens, count in words.items():
                merged_tokens = merge_pair(tokens, pair)
                updated[merged_tokens] += count

            words = dict(updated)

            if verbose:

                print("\n4. Corpus AFTER merge:")

                for tokens, count in words.items():
                    print(f"   {list(tokens)}: {count}")

                print("\n5. Updated vocabulary:")
                print(f"   {vocabulary}")

                print(f"\n6. Vocabulary size: {len(vocabulary)}")

        # Assign token IDs
        self.token_to_id = {
            token: index
            for index, token in enumerate(vocabulary)
        }

        self.id_to_token = {
            index: token
            for token, index in self.token_to_id.items()
        }

    def encode(self, word: str) -> list[str]:
        """Apply previously learned merge rules."""

        if not self.token_to_id:
            raise ValueError(
                "Train the tokenizer before encoding."
            )

        tokens = tuple(
            char if char in self.characters else UNKNOWN
            for char in word
        )

        for pair in self.merges:
            tokens = merge_pair(tokens, pair)

        return list(tokens)

    def tokens_to_ids(
        self,
        tokens: list[str],
    ) -> list[int]:
        """Convert tokens into embedding lookup indices."""

        if not self.token_to_id:
            raise ValueError(
                "Train the tokenizer before converting tokens."
            )

        return [
            self.token_to_id.get(
                token,
                self.token_to_id[UNKNOWN],
            )
            for token in tokens
        ]

    def ids_to_tokens(
        self,
        ids: list[int],
    ) -> list[str]:
        """Convert token IDs back into tokens."""

        return [
            self.id_to_token[index]
            for index in ids
        ]


def main() -> None:

    tokenizer = BPETokenizer()

    # Train the tokenizer
    tokenizer.train(
        CORPUS,
        num_merges=10,
    )

    # Encode a word not included in the training corpus
    word = "lowest"

    tokens = tokenizer.encode(word)

    ids = tokenizer.tokens_to_ids(tokens)

    print(f"\n{'=' * 60}")
    print("ENCODING DEMONSTRATION")
    print(f"{'=' * 60}")

    print("Input word:", word)
    print("Tokens:", tokens)
    print("Token IDs:", ids)
    print("IDs back to tokens:", tokenizer.ids_to_tokens(ids))


if __name__ == "__main__":
    main()
