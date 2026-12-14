import torch
from torch import nn


# Position-wise feed-forward network
class FeedForward(nn.Module):

    def __init__(self, d_model=64, d_ff=256):

        super().__init__()

        # Expand feature dimension
        self.expand = nn.Linear(d_model, d_ff)

        # Nonlinear activation
        self.relu = nn.ReLU()

        # Project back to model dimension
        self.project = nn.Linear(d_ff, d_model)

    def forward(self, x):

        hidden = self.relu(self.expand(x))

        return self.project(hidden)


# Test feed-forward network
if __name__ == "__main__":

    from attention import MultiHeadSelfAttention
    from data import get_batch
    from embeddings import InputEmbedding
    from student_info import STUDENT_ID
    from tokenizer import PAD_ID, VOCAB_SIZE, sp

    print("=" * 50)
    print(f"Student ID: {STUDENT_ID}")
    print("=" * 50)

    torch.manual_seed(0)

    # Generate batch
    X, _ = get_batch(sp["train"])

    # Initialize components
    embed = InputEmbedding(VOCAB_SIZE)
    attention = MultiHeadSelfAttention()
    norm = nn.LayerNorm(64)
    ffn = FeedForward()

    with torch.no_grad():

        # Generate embeddings
        x = embed(X)

        # Apply self-attention
        attn_out, _ = attention(
            x,
            X.eq(PAD_ID)
        )

        # Residual connection and layer normalization
        h = norm(x + attn_out)

        # Feed-forward computation
        hidden = ffn.relu(ffn.expand(h))

        out = ffn(h)

        print("\n--- Feed-Forward Test ---")

        print("FFN input:", h.shape)
        print("After ReLU:", hidden.shape)
        print("FFN output:", out.shape)

        # Verify hidden dimensions
        assert hidden.shape == (*X.shape, 256)

        # Verify ReLU produces non-negative values
        assert (hidden >= 0).all()

        # Verify output dimensions
        assert out.shape == h.shape

        print("\nDimension and activation tests passed!")

        # Test position-wise independence
        changed = h.clone()

        # Modify only the first position
        changed[:, 0, :] += 1.0

        new_out = ffn(changed)

        # Verify the first position changed
        assert not torch.allclose(
            out[:, 0],
            new_out[:, 0]
        )

        # Verify all remaining positions are unchanged
        torch.testing.assert_close(
            out[:, 1:],
            new_out[:, 1:]
        )

        print("Position-wise test passed!")

        print("\nAll feed-forward tests passed!")