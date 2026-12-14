import math

import torch
from torch import nn


class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        d_model=64,
        n_heads=4,
        max_len=128,
        causal=True
    ):

        super().__init__()

        if n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(
                "n_heads must be positive and divide d_model"
            )

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.causal = causal

        # Query, key and value projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)

        # Causal mask
        future = torch.ones(
            max_len,
            max_len,
            dtype=torch.bool
        ).triu(1)

        self.register_buffer(
            "future",
            future,
            persistent=False
        )

    def split_heads(self, x):

        B, T, _ = x.shape

        return x.reshape(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

    def forward(self, x, padding_mask=None):

        B, T, C = x.shape

        if T > self.future.size(0):
            raise ValueError("Sequence too long")

        # Generate Q, K and V
        q = self.split_heads(self.q_proj(x))
        k = self.split_heads(self.k_proj(x))
        v = self.split_heads(self.v_proj(x))

        # Scaled dot-product attention
        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        # Apply causal mask
        if self.causal:
            scores = scores.masked_fill(
                self.future[:T, :T],
                -torch.inf
            )

        # Apply padding mask
        if padding_mask is not None:
            scores = scores.masked_fill(
                padding_mask[:, None, None, :],
                -torch.inf
            )

        # Attention probabilities
        weights = torch.softmax(scores, dim=-1)

        # Weighted sum of values
        context = weights @ v

        # Concatenate heads
        merged = context.transpose(
            1, 2
        ).reshape(B, T, C)

        # Output projection
        output = self.out_proj(merged)

        return output, weights

if __name__ == "__main__":

    from data import get_batch, prepare_example
    from embeddings import InputEmbedding
    from student_info import STUDENT_ID
    from tokenizer import (
        PAD_ID, SEP_ID, VOCAB_SIZE, encode, sp
    )

    print("=" * 50)
    print(f"Student ID: {STUDENT_ID}")
    print("=" * 50)

    torch.manual_seed(0)

    X, _ = get_batch(sp["train"])

    embed = InputEmbedding(VOCAB_SIZE)
    attention = MultiHeadSelfAttention()

    with torch.no_grad():

        # Generate embeddings
        H = embed(X)

        # Identify padding positions
        padding = X.eq(PAD_ID)

        # Forward pass
        output, weights = attention(H, padding)

        B, T = X.shape

        print("\n--- Attention Test ---")
        print("Embedding shape:", H.shape)
        print("Output shape:", output.shape)
        print("Attention weights:", weights.shape)

        # Verify dimensions
        assert output.shape == (B, T, 64)
        assert weights.shape == (B, 4, T, T)

        # Verify attention probabilities
        row_sums = weights.sum(dim=-1)

        torch.testing.assert_close(
            row_sums,
            torch.ones_like(row_sums)
        )

        print("\nSoftmax test passed!")

        # Verify causal masking
        assert torch.count_nonzero(
            weights.triu(1)
        ) == 0

        print("Causal mask test passed!")

        # Verify padding masking
        assert torch.count_nonzero(
            weights.masked_select(
                padding[:, None, None, :]
            )
        ) == 0

        print("Padding mask test passed!")

        # Test whether future tokens affect earlier positions
        ids, _ = prepare_example(
            "sixth of may 1928",
            "1928-05-06"
        )

        sep = ids.tolist().index(SEP_ID)

        changed = ids.clone()
        changed[sep + 1] = encode("9")[0]

        pair = torch.stack([ids, changed])

        states, maps = attention(embed(pair))

        torch.testing.assert_close(
            states[0, :sep + 1],
            states[1, :sep + 1]
        )

        print("\nSEP index:", sep)

        print(
            "Weights on first answer digit:",
            maps[0, :, sep, sep + 1].tolist()
        )

        print("Prefix invariance test passed!")

        print("\nAll attention tests passed!")