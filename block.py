import torch
from torch import nn

from attention import MultiHeadSelfAttention
from feedforward import FeedForward


# Configurable post-norm transformer block
class TransformerBlock(nn.Module):

    def __init__(
        self,
        d_model=64,
        n_heads=4,
        d_ff=256,
        max_len=128,
        causal=True,
        use_ffn=True,
        use_skip_norm=True,
        pos_type="sinusoidal"
    ):

        super().__init__()

        # Multi-head self-attention
        self.attention = MultiHeadSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            max_len=max_len,
            causal=causal,
            pos_type=pos_type
        )

        # Optional feed-forward network
        self.ffn = (
            FeedForward(d_model, d_ff)
            if use_ffn else None
        )

        # First layer normalization
        self.norm1 = (
            nn.LayerNorm(d_model)
            if use_skip_norm else None
        )

        # Second layer normalization
        self.norm2 = (
            nn.LayerNorm(d_model)
            if use_skip_norm and use_ffn else None
        )

    def forward(self, x, padding_mask=None):

        # Self-attention sublayer
        attn_out, weights = self.attention(
            x,
            padding_mask
        )

        # First residual connection and normalization
        if self.norm1 is not None:

            h = self.norm1(x + attn_out)

        else:

            h = attn_out

        # Feed-forward sublayer
        if self.ffn is not None:

            ffn_out = self.ffn(h)

            # Second residual connection and normalization
            if self.norm2 is not None:

                h = self.norm2(h + ffn_out)

            else:

                h = ffn_out

        return h, weights


# Test transformer block
if __name__ == "__main__":

    from data import get_batch
    from embeddings import InputEmbedding
    from student_info import STUDENT_ID
    from tokenizer import PAD_ID, VOCAB_SIZE, sp

    print("=" * 50)
    print(f"Student ID: {STUDENT_ID}")
    print("=" * 50)

    torch.manual_seed(0)

    # Generate training batch
    X, _ = get_batch(sp["train"])

    padding = X.eq(PAD_ID)

    B, T = X.shape

    # Initialize base components
    embed = InputEmbedding(VOCAB_SIZE)

    block = TransformerBlock()

    with torch.no_grad():

        # Generate embeddings
        x = embed(X)

        # Forward pass
        out, weights = block(x, padding)

        print("\n--- Base Transformer Block Test ---")

        print("Input shape:", x.shape)
        print("Output shape:", out.shape)
        print("Attention weights:", weights.shape)

        # Verify dimensions
        assert out.shape == x.shape
        assert weights.shape == (B, 4, T, T)

        print("\nDimension tests passed!")

        # Verify post-norm architecture
        attn_out, _ = block.attention(x, padding)

        h = block.norm1(x + attn_out)

        expected = block.norm2(h + block.ffn(h))

        torch.testing.assert_close(out, expected)

        print("Post-norm order passed!")

        # Verify layer normalization
        valid = out[~padding]

        means = valid.mean(dim=-1)

        stds = valid.std(
            dim=-1,
            correction=0
        )

        print("\n--- Layer Normalization Test ---")

        print("Average mean:", means.mean().item())

        print(
            "Average standard deviation:",
            stds.mean().item()
        )

        assert means.abs().max() < 1e-5
        assert (stds - 1).abs().max() < 1e-3

        print("\nPer-token normalization passed!")

        # Test all positional encoding modes
        print("\n--- Positional Encoding Integration ---")

        for mode in [
            "sinusoidal",
            "none",
            "learned",
            "rope"
        ]:

            test_embed = InputEmbedding(
                VOCAB_SIZE,
                pos_type=mode
            )

            test_block = TransformerBlock(
                pos_type=mode
            )

            test_x = test_embed(X)

            test_out, test_weights = test_block(
                test_x,
                padding
            )

            print(
                f"{mode:<15} "
                f"Output: {test_out.shape}"
            )

            # Verify shapes
            assert test_out.shape == (B, T, 64)

            assert test_weights.shape == (B, 4, T, T)

            # Verify positional configuration
            assert test_block.attention.pos_type == mode

            # Verify numerical stability
            assert torch.isfinite(test_out).all()

        print("\nAll transformer block tests passed!")