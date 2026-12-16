import math

import torch
from torch import nn

from embeddings import sinusoidal_positions


class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        d_model=64,
        n_heads=4,
        max_len=128,
        causal=True,
        pos_type="sinusoidal"
    ):

        super().__init__()

        if n_heads < 1 or d_model % n_heads != 0:

            raise ValueError(
                "n_heads must be positive and divide d_model"
            )

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.causal = causal
        self.pos_type = pos_type

        # Query, key and value projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)

        # Causal attention mask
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

        # Prepare rotary positional encoding
        if self.pos_type == "rope":

            if self.head_dim % 2 != 0:

                raise ValueError(
                    "RoPE requires an even head dimension"
                )

            rope_table = sinusoidal_positions(
                max_len,
                self.head_dim
            )

            # Extract sine values
            self.register_buffer(
                "rope_sin",
                rope_table[:, 0::2],
                persistent=False
            )

            # Extract cosine values
            self.register_buffer(
                "rope_cos",
                rope_table[:, 1::2],
                persistent=False
            )

    # Split embedding into attention heads
    def split_heads(self, x):

        B, T, _ = x.shape

        return x.reshape(
            B,
            T,
            self.n_heads,
            self.head_dim
        ).transpose(1, 2)

    # Apply rotary positional encoding
    def apply_rope(self, x):

        T = x.size(-2)

        # Select required positional frequencies
        sin = self.rope_sin[:T][None, None, :, :]
        cos = self.rope_cos[:T][None, None, :, :]

        # Separate even and odd dimensions
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        # Apply rotation equations
        rotated_even = (
            x_even * cos - x_odd * sin
        )

        rotated_odd = (
            x_even * sin + x_odd * cos
        )

        # Interleave rotated dimensions
        rotated = torch.stack(
            (rotated_even, rotated_odd),
            dim=-1
        )

        return rotated.flatten(-2)

    def forward(self, x, padding_mask=None):

        B, T, C = x.shape

        if T > self.future.size(0):

            raise ValueError(
                "Sequence too long"
            )

        # Generate queries, keys and values
        q = self.split_heads(self.q_proj(x))
        k = self.split_heads(self.k_proj(x))
        v = self.split_heads(self.v_proj(x))

        # Apply RoPE to queries and keys
        if self.pos_type == "rope":

            q = self.apply_rope(q)
            k = self.apply_rope(k)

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

        # Convert scores into probabilities
        weights = torch.softmax(
            scores,
            dim=-1
        )

        # Weighted sum of values
        context = weights @ v

        # Concatenate attention heads
        merged = context.transpose(
            1, 2
        ).reshape(B, T, C)

        # Output projection
        output = self.out_proj(merged)

        return output, weights


# Test attention implementation
if __name__ == "__main__":

    from data import get_batch, prepare_example
    from embeddings import InputEmbedding
    from student_info import STUDENT_ID

    from tokenizer import (
        PAD_ID,
        SEP_ID,
        VOCAB_SIZE,
        encode,
        sp
    )

    print("=" * 50)
    print(f"Student ID: {STUDENT_ID}")
    print("=" * 50)

    torch.manual_seed(0)

    # Generate training batch
    X, _ = get_batch(sp["train"])

    padding = X.eq(PAD_ID)

    B, T = X.shape

    # Initialize base configuration
    embed = InputEmbedding(VOCAB_SIZE)

    attention = MultiHeadSelfAttention()

    with torch.no_grad():

        # Generate embeddings
        H = embed(X)

        # Forward pass
        output, weights = attention(
            H,
            padding
        )

        print("\n--- Base Attention Test ---")

        print("Embedding shape:", H.shape)
        print("Output shape:", output.shape)
        print("Attention weights:", weights.shape)

        # Verify dimensions
        assert output.shape == (B, T, 64)
        assert weights.shape == (B, 4, T, T)

        # Verify softmax probabilities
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

        # Verify prefix invariance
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

        print("Prefix invariance test passed!")

        # Test RoPE configuration
        print("\n--- RoPE Attention Test ---")

        rope_embed = InputEmbedding(
            vocab_size=VOCAB_SIZE,
            pos_type="rope"
        )

        rope_attention = MultiHeadSelfAttention(
            d_model=64,
            n_heads=4,
            pos_type="rope"
        )

        # Generate embeddings without additive positions
        rope_H = rope_embed(X)

        # Forward pass through rotary attention
        rope_output, rope_weights = rope_attention(
            rope_H,
            padding
        )

        print("Input shape:", rope_H.shape)
        print("Output shape:", rope_output.shape)

        print(
            "RoPE attention weights:",
            rope_weights.shape
        )

        print(
            "RoPE sine table:",
            rope_attention.rope_sin.shape
        )

        print(
            "RoPE cosine table:",
            rope_attention.rope_cos.shape
        )

        # Verify dimensions
        assert rope_output.shape == (B, T, 64)

        assert rope_weights.shape == (B, 4, T, T)

        # Verify RoPE causal masking
        assert torch.count_nonzero(
            rope_weights.triu(1)
        ) == 0

        print("\nRoPE causal mask test passed!")

        # Verify rotation preserves vector magnitude
        q = rope_attention.split_heads(
            rope_attention.q_proj(rope_H)
        )

        rotated_q = rope_attention.apply_rope(q)

        torch.testing.assert_close(
            torch.norm(q, dim=-1),
            torch.norm(rotated_q, dim=-1),
            atol=1e-5,
            rtol=1e-5
        )

        print("Rotation magnitude test passed!")

        # Position zero has zero rotation
        torch.testing.assert_close(
            q[:, :, 0, :],
            rotated_q[:, :, 0, :]
        )

        print("Position zero test passed!")

        # Verify rotation changes later positions
        assert not torch.allclose(
            q[:, :, 1, :],
            rotated_q[:, :, 1, :]
        )

        print("Position rotation test passed!")

        # Verify no additional trainable parameters
        base_params = sum(
            p.numel()
            for p in attention.parameters()
        )

        rope_params = sum(
            p.numel()
            for p in rope_attention.parameters()
        )

        print("\nBase attention parameters:", base_params)
        print("RoPE attention parameters:", rope_params)

        assert base_params == rope_params

        print("\nAll attention and RoPE tests passed!")