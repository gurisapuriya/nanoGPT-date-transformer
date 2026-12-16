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


# Configurable input embedding layer
class InputEmbedding(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=64,
        max_len=128,
        pos_type="sinusoidal"
    ):

        super().__init__()

        self.scale = math.sqrt(d_model)
        self.max_len = max_len
        self.pos_type = pos_type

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

        # Fixed sinusoidal positional encoding
        if pos_type == "sinusoidal":

            self.register_buffer(
                "pe",
                sinusoidal_positions(max_len, d_model)
            )

        # Learned positional encoding
        elif pos_type == "learned":

            self.position = nn.Embedding(
                max_len,
                d_model
            )

        # No additive positional encoding
        # RoPE will be applied inside attention
        elif pos_type in ("none", "rope"):

            pass

        else:

            raise ValueError(
                f"Unknown position type: {pos_type}"
            )

    def forward(self, ids):

        length = ids.size(1)

        # Check maximum sequence length
        if length > self.max_len:

            raise ValueError(
                "Sequence exceeds maximum length"
            )

        # Scale token embeddings
        token_embeddings = self.token(ids) * self.scale

        # Apply sinusoidal positional encoding
        if self.pos_type == "sinusoidal":

            position_embeddings = self.pe[:length]

            return token_embeddings + position_embeddings

        # Apply learned positional encoding
        elif self.pos_type == "learned":

            positions = torch.arange(
                length,
                device=ids.device
            )

            position_embeddings = self.position(positions)

            return token_embeddings + position_embeddings

        # No positions or RoPE
        else:

            return token_embeddings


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

    # Initialize base embedding layer
    layer = InputEmbedding(
        vocab_size=VOCAB_SIZE,
        d_model=64,
        max_len=128,
        pos_type="sinusoidal"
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
        p.numel()
        for p in layer.parameters()
    )

    print("Trainable parameters:", num_params)

    # Verify output dimensions
    assert H.shape == (*X.shape, 64)
    assert num_params == 2496

    # Inspect sinusoidal positional encodings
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

    # Sinusoidal encoding distinguishes positions
    assert not torch.allclose(
        encoded[0, 14],
        encoded[0, 19]
    )

    print("\nSame digit, different positions: test passed!")
    print("Embedding tests passed!")

    # Test all positional encoding configurations
    print("\n--- Positional Encoding Modes ---")

    for mode in [
        "sinusoidal",
        "none",
        "learned",
        "rope"
    ]:

        test_layer = InputEmbedding(
            vocab_size=VOCAB_SIZE,
            d_model=64,
            max_len=128,
            pos_type=mode
        )

        output = test_layer(X)

        # Count trainable parameters
        params = sum(
            p.numel()
            for p in test_layer.parameters()
        )

        print(
            f"{mode:<15} "
            f"Shape: {output.shape} "
            f"Parameters: {params:,}"
        )

        # Verify output shape
        assert output.shape == (*X.shape, 64)

        # Verify parameter counts
        if mode == "learned":

            assert params == 10688

        else:

            assert params == 2496

        # Verify positional encoding behaviour
        test_output = test_layer(ids)

        if mode in ("sinusoidal", "learned"):

            assert not torch.allclose(
                test_output[0, 14],
                test_output[0, 19]
            )

        else:

            assert torch.allclose(
                test_output[0, 14],
                test_output[0, 19]
            )

    print("\nAll embedding modes passed!")