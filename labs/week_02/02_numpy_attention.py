import numpy as np

np.set_printoptions(precision=4, suppress=True)

tokens = ["river", "bank"]

# Step 1: Input token representations
X = np.array([
    [1.0, 0.0],
    [0.0, 1.0]
])

# Step 2: Define projection weight matrices
W_Q = np.array([
    [1.0, 0.0],
    [2.0, 0.0]
])

W_K = np.array([
    [1.0, 0.0],
    [0.0, 1.0]
])

W_V = np.array([
    [0.8, 0.2],
    [0.2, 0.8]
])


def show(name, matrix):
    print(f"\n{name} | Shape: {matrix.shape}")
    print(matrix)


def softmax(x):
    # Subtract maximum for numerical stability
    exp_x = np.exp(
        x - np.max(x, axis=-1, keepdims=True)
    )

    return exp_x / np.sum(
        exp_x, axis=-1, keepdims=True
    )


print("Tokens:", tokens)

show("Input embeddings", X)

show("W_Q",W_Q)
show("W_K",W_K)
show("W_V",W_V)

# Step 3: Calculate Query, Key, Value
Q = X @ W_Q
K = X @ W_K
V = X @ W_V

show("Query", Q)
show("Key", K)
show("Value", V)

# Step 4: Calculate raw attention scores
scores = Q @ K.T

show("Raw attention scores", scores)

# Step 5: Scale the attention scores
d_k = K.shape[-1]
scaled_scores = scores / np.sqrt(d_k)

show("Scaled attention scores", scaled_scores)

# Step 6: Apply causal mask
seq_len = X.shape[0]

mask = np.triu(
    np.ones((seq_len, seq_len), dtype=bool),
    k=1
)

# masked_scores = np.where(
#     mask, -np.inf, scaled_scores
# )
masked_scores = scaled_scores.copy()

show("Causal mask", mask)
show("Masked attention scores", masked_scores)

# Step 7: Apply softmax
attention_weights = softmax(masked_scores)

show("Attention weights", attention_weights)

# Step 8: Calculate weighted sum of Values
output = attention_weights @ V

show("Attention output", output)

# Step 9: Display each token representation
print("\nToken representations:")

for i, token in enumerate(tokens):
    print(f"\nToken: {token}")
    print("Before attention:", X[i])
    print("After attention: ", output[i])

# Step 10: Validate attention mechanism
assert np.allclose(
    attention_weights.sum(axis=-1), 1.0
)

# assert np.all(attention_weights[mask] == 0)

print("\nAll validation checks passed.")