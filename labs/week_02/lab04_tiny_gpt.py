import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_printoptions(precision=4, sci_mode=False)


def show(name, matrix, trace):
    if trace:
        print(f"\n{name} | Shape: {tuple(matrix.shape)}")
        print(matrix.detach())


class CausalSelfAttention(nn.Module):

    def __init__(self, d_model, num_heads):
        super().__init__()

        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, trace=False):

        B, T, C = x.shape

        # Display projection matrices
        show("W_Q", self.W_Q.weight.T, trace)
        show("W_K", self.W_K.weight.T, trace)
        show("W_V", self.W_V.weight.T, trace)
        show("W_O", self.W_O.weight.T, trace)

        # Calculate Q, K, V
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        show("Full Query", Q, trace)
        show("Full Key", K, trace)
        show("Full Value", V, trace)

        # Split into attention heads
        Q = Q.reshape(
            B, T, self.num_heads, self.d_head
        ).transpose(1, 2)

        K = K.reshape(
            B, T, self.num_heads, self.d_head
        ).transpose(1, 2)

        V = V.reshape(
            B, T, self.num_heads, self.d_head
        ).transpose(1, 2)

        show("Query heads", Q, trace)
        show("Key heads", K, trace)
        show("Value heads", V, trace)

        # Raw attention scores
        scores = Q @ K.transpose(-2, -1)
        show("Raw attention scores", scores, trace)

        # Scaling
        scores = scores / math.sqrt(self.d_head)
        show("Scaled attention scores", scores, trace)

        # Causal masking
        mask = torch.triu(
            torch.ones(
                T, T, dtype=torch.bool, device=x.device
            ),
            diagonal=1
        )

        scores = scores.masked_fill(mask, float("-inf"))

        show("Causal mask", mask, trace)
        show("Masked attention scores", scores, trace)

        # Softmax
        weights = torch.softmax(scores, dim=-1)
        show("Attention weights", weights, trace)

        # Weighted sum of Values
        heads = weights @ V
        show("Individual head outputs", heads, trace)

        # Concatenate heads
        combined = heads.transpose(1, 2).reshape(B, T, C)
        show("Concatenated heads", combined, trace)

        # Output projection
        output = self.W_O(combined)
        show("Attention output", output, trace)

        return output


class TransformerBlock(nn.Module):

    def __init__(self, d_model, num_heads):
        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(
            d_model, num_heads
        )

        self.ln2 = nn.LayerNorm(d_model)

        self.W1 = nn.Linear(
            d_model, d_model * 4, bias=False
        )

        self.W2 = nn.Linear(
            d_model * 4, d_model, bias=False
        )

    def forward(self, x, trace=False):

        show("Transformer block input", x, trace)

        # Pre-normalization
        normalized = self.ln1(x)
        show("First LayerNorm output", normalized, trace)

        # Multi-head attention
        attention_output = self.attention(
            normalized, trace
        )

        # First residual connection
        x = x + attention_output
        show("First residual output", x, trace)

        # Second normalization
        normalized = self.ln2(x)
        show("Second LayerNorm output", normalized, trace)

        # Feed-forward network
        show("FFN W1", self.W1.weight.T, trace)

        expanded = self.W1(normalized)
        show("FFN expanded representation", expanded, trace)

        activated = F.gelu(expanded)
        show("After GELU activation", activated, trace)

        show("FFN W2", self.W2.weight.T, trace)

        ffn_output = self.W2(activated)
        show("FFN output", ffn_output, trace)

        # Second residual connection
        x = x + ffn_output
        show("Second residual output", x, trace)

        return x


class TinyGPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=4,
        num_heads=2,
        num_layers=1,
        max_seq_len=8
    ):
        super().__init__()

        self.max_seq_len = max_seq_len

        self.token_embedding = nn.Embedding(
            vocab_size, d_model
        )

        self.position_embedding = nn.Embedding(
            max_seq_len, d_model
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(
            d_model, vocab_size, bias=False
        )

    def forward(self, token_ids, trace=False):

        B, T = token_ids.shape

        assert T <= self.max_seq_len

        positions = torch.arange(
            T, device=token_ids.device
        )

        show("Token IDs", token_ids, trace)
        show("Position IDs", positions, trace)

        show(
            "Token embedding matrix",
            self.token_embedding.weight,
            trace
        )

        show(
            "Position embedding matrix",
            self.position_embedding.weight,
            trace
        )

        # Embedding lookup
        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.position_embedding(positions)

        show("Token embeddings", token_vectors, trace)
        show("Positional embeddings", position_vectors, trace)

        # Combine token and positional embeddings
        x = token_vectors + position_vectors
        show("Combined embeddings", x, trace)

        # Transformer blocks
        for i, block in enumerate(self.blocks):

            if trace:
                print(f"\n{'=' * 40}")
                print(f"TRANSFORMER BLOCK {i + 1}")
                print("=" * 40)

            x = block(x, trace)

        # Final normalization
        x = self.final_norm(x)
        show("Final normalized representation", x, trace)

        # LM Head
        show("LM Head weights", self.lm_head.weight.T, trace)

        logits = self.lm_head(x)
        show("Vocabulary logits", logits, trace)

        return logits


if __name__ == "__main__":

    torch.manual_seed(42)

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

    tokens = ["river", "bank"]

    token_ids = torch.tensor([[
        token_to_id[token] for token in tokens
    ]])

    model = TinyGPT(vocab_size=len(vocabulary))

    print("Vocabulary:", vocabulary)
    print("Input tokens:", tokens)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", total_parameters)

    model.eval()

    with torch.no_grad():

        logits = model(token_ids, trace=True)

        # Use the last token to predict the next token
        next_token_logits = logits[0, -1]

        probabilities = torch.softmax(
            next_token_logits, dim=-1
        )

        print("\nNext-token probabilities:")

        for token, probability in zip(
            vocabulary, probabilities
        ):
            print(f"{token:10s}: {probability.item():.4f}")

        predicted_id = probabilities.argmax().item()

        print("\nPredicted next token:", vocabulary[predicted_id])

        assert logits.shape == (1, 2, len(vocabulary))
        assert torch.allclose(
            probabilities.sum(), torch.tensor(1.0)
        )

        print("\nAll validation checks passed.")