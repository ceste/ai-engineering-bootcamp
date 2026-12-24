import math
import torch

torch.set_printoptions(precision=4, sci_mode=False)

tokens = ["river", "bank"]

d_model = 4
num_heads = 2
d_head = d_model // num_heads

# Step 1: Input embeddings
X = torch.tensor([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0]
])

# Step 2: Projection matrices
W_Q = torch.tensor([
    [1.0, 0.0, 1.0, 0.0],
    [2.0, 0.0, 0.0, 2.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]
])

W_K = torch.tensor([
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]
])

W_V = torch.tensor([
    [0.8, 0.2, 0.6, 0.4],
    [0.2, 0.8, 0.1, 0.9],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]
])

# Identity matrix for simplified output projection
W_O = torch.eye(d_model)


def show(name, matrix):
    print(f"\n{name} | Shape: {tuple(matrix.shape)}")
    print(matrix)


print("Tokens:", tokens)
print("Model dimension:", d_model)
print("Number of heads:", num_heads)
print("Dimension per head:", d_head)

show("Input embeddings", X)
show("W_Q", W_Q)
show("W_K", W_K)
show("W_V", W_V)
show("W_O", W_O)

# Step 3: Calculate full Q, K, V
Q = X @ W_Q
K = X @ W_K
V = X @ W_V

show("Full Query", Q)
show("Full Key", K)
show("Full Value", V)

# Step 4: Separate into attention heads
seq_len = X.shape[0]

Q_heads = Q.reshape(
    seq_len, num_heads, d_head
).transpose(0, 1)

K_heads = K.reshape(
    seq_len, num_heads, d_head
).transpose(0, 1)

V_heads = V.reshape(
    seq_len, num_heads, d_head
).transpose(0, 1)

show("Query heads", Q_heads)
show("Key heads", K_heads)
show("Value heads", V_heads)

# Step 5: Create causal mask
mask = torch.triu(
    torch.ones(seq_len, seq_len, dtype=torch.bool),
    diagonal=1
)

show("Causal mask", mask)

head_outputs = []

# Step 6: Calculate attention independently per head
for h in range(num_heads):

    print(f"\n{'=' * 40}")
    print(f"HEAD {h + 1}")
    print("=" * 40)

    q = Q_heads[h]
    k = K_heads[h]
    v = V_heads[h]

    show("Query", q)
    show("Key", k)
    show("Value", v)

    scores = q @ k.T
    show("Raw attention scores", scores)

    scaled_scores = scores / math.sqrt(d_head)
    show("Scaled attention scores", scaled_scores)

    masked_scores = scaled_scores.masked_fill(
        mask, float("-inf")
    )
    show("Masked attention scores", masked_scores)

    weights = torch.softmax(masked_scores, dim=-1)
    show("Attention weights", weights)

    output = weights @ v
    show("Head output", output)

    head_outputs.append(output)

    # Validate each attention head
    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(seq_len)
    )

    assert torch.all(weights[mask] == 0)

# Step 7: Concatenate attention head outputs
print(f"\n{'=' * 40}")
print("COMBINE ATTENTION HEADS")
print("=" * 40)

combined = torch.cat(head_outputs, dim=-1)
show("Concatenated output", combined)

# Step 8: Output projection
final_output = combined @ W_O
show("Final attention output", final_output)

# Step 9: Validate output dimensions
assert final_output.shape == X.shape

print("\nAll validation checks passed.")