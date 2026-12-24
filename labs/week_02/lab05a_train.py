import torch
import torch.nn.functional as F
from pathlib import Path

from lab04_tiny_gpt import TinyGPT

torch.manual_seed(42)
torch.set_num_threads(1)

# Step 1: Vocabulary
vocabulary = [
    "river",
    "bank",
    "water",
    "money",
    "flows",
    "<eos>"
]

token_to_id = {
    token: i
    for i, token in enumerate(vocabulary)
}

vocab_size = len(vocabulary)

# Step 2: Training corpus
corpus = [
    "river bank water <eos>",
    "bank money flows <eos>",
    "river water flows <eos>"
]

encoded = torch.tensor([
    [token_to_id[token] for token in sentence.split()]
    for sentence in corpus
])

# Step 3: Create inputs and targets
X = encoded[:, :-1]
Y = encoded[:, 1:]

print("Training corpus:", corpus)
print("\nEncoded corpus:")
print(encoded)

print("\nInput X:", X.shape)
print(X)

print("\nTarget Y:", Y.shape)
print(Y)

# Step 4: Initialize the same model
model = TinyGPT(vocab_size=vocab_size)

learning_rate = 0.1
num_steps = 300

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=learning_rate
)


# Helper: inspect next-token probabilities
@torch.no_grad()
def inspect_prediction(prompt):

    ids = torch.tensor([[
        token_to_id[token]
        for token in prompt.split()
    ]])

    logits = model(ids)[0, -1]
    probabilities = torch.softmax(logits, dim=-1)

    print(f"\nPrompt: {prompt}")

    for token, probability in zip(
        vocabulary, probabilities
    ):
        print(f"{token:10s}: {probability.item():.4f}")

    predicted_id = probabilities.argmax().item()

    print("Predicted token:", vocabulary[predicted_id])


# Step 5: Inspect untrained model
print("\n===== BEFORE TRAINING =====")

inspect_prediction("river bank")

model.train()

# Track one LM Head weight:
# water token, first input dimension
water_id = token_to_id["water"]
tracked_weight = model.lm_head.weight

# Step 6: Training loop
for step in range(1, num_steps + 1):

    # Clear previous gradients
    optimizer.zero_grad()

    # Forward pass
    logits = model(X)

    # Cross-entropy loss
    token_losses = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        Y.reshape(-1),
        reduction="none"
    )

    loss = token_losses.mean()

    # Inspect the first training step
    if step == 1:

        print("\n===== FIRST TRAINING STEP =====")

        print("Logits shape:", logits.shape)

        print("\nTarget probabilities:")

        probabilities = torch.softmax(logits, dim=-1)

        for b in range(X.shape[0]):

            for t in range(X.shape[1]):

                current = vocabulary[X[b, t].item()]
                target = vocabulary[Y[b, t].item()]

                probability = probabilities[
                    b, t, Y[b, t]
                ].item()

                token_loss = token_losses.reshape(
                    Y.shape
                )[b, t].item()

                print(
                    f"{current:8s} -> {target:8s} | "
                    f"Probability: {probability:.4f} | "
                    f"Loss: {token_loss:.4f}"
                )

        old_weight = tracked_weight[water_id, 0].item()

        print("\nTracked weight before update:", old_weight)

    # Backpropagation
    loss.backward()

    if step == 1:

        gradient = tracked_weight.grad[
            water_id, 0
        ].item()

        print("Gradient:", gradient)

        expected_weight = (
            old_weight - learning_rate * gradient
        )

        print("Expected updated weight:", expected_weight)

    # Update all trainable parameters
    optimizer.step()

    if step == 1:

        actual_weight = tracked_weight[
            water_id, 0
        ].item()

        print("Actual updated weight:", actual_weight)

        assert abs(
            actual_weight - expected_weight
        ) < 1e-6

    if step == 1 or step % 50 == 0:
        print(f"Step {step:3d} | Loss: {loss.item():.4f}")


# Step 7: Inspect trained model
model.eval()

print("\n===== AFTER TRAINING =====")

with torch.no_grad():

    final_logits = model(X)

    final_loss = F.cross_entropy(
        final_logits.reshape(-1, vocab_size),
        Y.reshape(-1)
    )

    print("Final training loss:", final_loss.item())

inspect_prediction("river bank")
inspect_prediction("bank")

# Step 8: Save trained model
checkpoint_dir = Path(__file__).parent / "checkpoints"
checkpoint_dir.mkdir(exist_ok=True)

checkpoint_path = checkpoint_dir / "tiny_gpt.pt"

torch.save({
    "model_state_dict": model.state_dict(),
    "vocabulary": vocabulary
}, checkpoint_path)

print("\nSaved checkpoint:", checkpoint_path)