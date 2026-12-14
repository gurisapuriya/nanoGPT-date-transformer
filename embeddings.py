import math

import torch
from torch import nn


# Generate fixed sinusoidal positional encodings
def sinusoidal_positions(max_len, d_model):

    if d_model % 2:
        raise ValueError(
            "Sine/cosine pairs require an even d_model"
        )

    # Position indices
    positions = torch.arange(
        max_len,
        dtype=torch.float32
    )[:, None]

    # Even embedding dimensions
    even_dims = torch.arange(
        0, d_model, 2,
        dtype=torch.float32
    )

    # Calculate angles
    angles = positions / (
        10000 ** (even_dims / d_model)
    )

    # Construct positional encoding matrix
    pe = torch.zeros(max_len, d_model)

    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)

    return pe


# Input embedding layer
class InputEmbedding(nn.Module):

    def __init__(self, vocab_size, d_model=64, max_len=128):

        super().__init__()

        # Embedding scaling factor
        self.scale = math.sqrt(d_model)

        # Trainable token embeddings
        self.token = nn.Embedding(
            vocab_size,
            d_model
        )

        # Initialize embedding weights
        nn.init.normal_(
            self.token.weight,
            std=1 / self.scale
        )

        # Fixed positional encoding
        self.register_buffer(
            "pe",
            sinusoidal_positions(max_len, d_model)
        )

    def forward(self, ids):

        length = ids.size(1)

        if length > self.pe.size(0):
            raise ValueError(
                "Sequence exceeds the position table"
            )

        # Scale token embeddings
        token_embeddings = self.token(ids) * self.scale

        # Select required positions
        position_embeddings = self.pe[:length]

        # Combine token and position information
        return token_embeddings + position_embeddings


# Test embedding layer
if __name__ == "__main__":

    from data import get_batch, prepare_example
    from student_info import STUDENT_ID
    from tokenizer import VOCAB_SIZE, sp

    print("=" * 50)
    print(f"Student ID: {STUDENT_ID}")
    print("=" * 50)

    torch.manual_seed(0)

    # Generate training batch
    X, _ = get_batch(sp["train"])

    # Initialize embedding layer
    layer = InputEmbedding(
        vocab_size=VOCAB_SIZE,
        d_model=64,
        max_len=128
    )

    # Forward pass
    H = layer(X)

    print("\n--- Embedding Layer Test ---")

    print("Input shape:", X.shape)
    print("Output shape:", H.shape)

    print(
        "Token embedding matrix:",
        layer.token.weight.shape
    )

    print(
        "Positional encoding matrix:",
        layer.pe.shape
    )

    # Count trainable parameters
    num_params = sum(
        p.numel() for p in layer.parameters()
    )

    print("Trainable parameters:", num_params)

    # Verify output dimensions
    assert H.shape == (*X.shape, 64)
    assert num_params == 2496

    # Inspect positional encodings
    print("\n--- Positional Encoding Samples ---")

    for i in range(5):
        print(f"Position {i}: {layer.pe[i, :6]}")

    # Test identical tokens at different positions
    x, _ = prepare_example(
        "sixth of may 1928",
        "1928-05-06"
    )

    ids = x.unsqueeze(0)

    raw = layer.token(ids)
    encoded = layer(ids)

    # Both positions contain the digit 1
    assert torch.equal(
        raw[0, 14],
        raw[0, 19]
    )

    assert not torch.allclose(
        encoded[0, 14],
        encoded[0, 19]
    )

    print("\nSame digit, different positions: test passed!")
    print("Embedding tests passed!")