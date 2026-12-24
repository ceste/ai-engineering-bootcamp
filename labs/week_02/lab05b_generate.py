import torch
from pathlib import Path

from lab04_tiny_gpt import TinyGPT

torch.set_num_threads(1)

# Step 1: Load trained model checkpoint
checkpoint_path = (
    Path(__file__).parent
    / "checkpoints"
    / "tiny_gpt.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

vocabulary = checkpoint["vocabulary"]

token_to_id = {
    token: i
    for i, token in enumerate(vocabulary)
}

# Step 2: Reconstruct model
model = TinyGPT(vocab_size=len(vocabulary))

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Trained model loaded.")
print("Vocabulary:", vocabulary)


# Step 3: Autoregressive generation
@torch.no_grad()
def generate(prompt, max_new_tokens=5):

    tokens = prompt.split()

    if not tokens:
        raise ValueError("Prompt cannot be empty")

    # Convert prompt to token IDs
    token_ids = [
        token_to_id[token]
        for token in tokens
    ]

    print("\n" + "=" * 45)
    print("Original prompt:", prompt)
    print("Original token IDs:", token_ids)

    for step in range(1, max_new_tokens + 1):

        # Stop if EOS has already been generated
        if token_ids[-1] == token_to_id["<eos>"]:
            print("\nStopping: EOS reached.")
            break

        # Respect model context length
        if len(token_ids) >= model.max_seq_len:
            print("\nStopping: context limit reached.")
            break

        print(f"\nGENERATION STEP {step}")

        current_tokens = [
            vocabulary[i] for i in token_ids
        ]

        print("Current context:", current_tokens)

        # Step 4: Forward pass
        X = torch.tensor([token_ids])

        logits = model(X)

        print("Input shape:", X.shape)
        print("Logits shape:", logits.shape)

        # Only use logits from the last token
        next_token_logits = logits[0, -1]

        print("Last-token logits:")
        print(next_token_logits)

        # Step 5: Convert logits to probabilities
        probabilities = torch.softmax(
            next_token_logits,
            dim=-1
        )

        print("\nNext-token probabilities:")

        for token, probability in zip(
            vocabulary, probabilities
        ):
            print(
                f"{token:10s}: {probability.item():.4f}"
            )

        # Step 6: Greedy decoding
        next_token_id = probabilities.argmax().item()
        next_token = vocabulary[next_token_id]

        print("\nSelected token:", next_token)

        # Step 7: Append selected token
        token_ids.append(next_token_id)

        print("Updated token IDs:", token_ids)

        # Step 8: Stop at EOS
        if next_token == "<eos>":
            print("Stopping: EOS reached.")
            break

    generated_tokens = [
        vocabulary[i] for i in token_ids
    ]

    result = " ".join(generated_tokens)

    print("\nFinal sequence:", result)

    return result


# Step 9: Generation experiments

# Familiar training contexts
generate("river bank")
generate("bank")

# Ambiguous context
generate("river")

# Unseen context built from familiar tokens
generate("water bank")