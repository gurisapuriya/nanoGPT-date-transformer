import torch
from torch import nn

from block import TransformerBlock
from embeddings import InputEmbedding


# Configurable decoder-only transformer
class NanoGPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        pad_id,
        d_model=64,
        n_heads=4,
        d_ff=256,
        n_layers=4,
        max_len=128,
        causal=True,
        use_ffn=True,
        use_skip_norm=True,
        pos_type="sinusoidal"
    ):

        super().__init__()

        self.pad_id = pad_id
        self.pos_type = pos_type

        # Validate positional configuration
        if pos_type not in (
            "sinusoidal",
            "none",
            "learned",
            "rope"
        ):

            raise ValueError(
                f"Unknown positional encoding: {pos_type}"
            )

        # Configurable token and positional embeddings
        self.embedding = InputEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_len=max_len,
            pos_type=pos_type
        )

        # Independent transformer blocks
        self.blocks = nn.ModuleList([

            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                max_len=max_len,
                causal=causal,
                use_ffn=use_ffn,
                use_skip_norm=use_skip_norm,
                pos_type=pos_type
            )

            for _ in range(n_layers)
        ])

        # Vocabulary projection
        self.lm_head = nn.Linear(
            d_model,
            vocab_size
        )

    def forward(self, ids):

        # Generate padding mask
        padding_mask = ids.eq(self.pad_id)

        # Generate input embeddings
        h = self.embedding(ids)

        last_attention = None

        # Pass through transformer blocks
        for block in self.blocks:

            h, last_attention = block(
                h,
                padding_mask
            )

        # Generate vocabulary logits
        logits = self.lm_head(h)

        return logits, last_attention


# Test complete nanoGPT model
if __name__ == "__main__":

    from data import get_batch
    from student_info import STUDENT_ID

    from tokenizer import (
        PAD_ID,
        SEP_ID,
        VOCAB_SIZE,
        sp
    )

    print("=" * 60)
    print(f"Student ID: {STUDENT_ID}")
    print("=" * 60)

    torch.manual_seed(0)

    # Initialize original base model
    model = NanoGPT(
        vocab_size=VOCAB_SIZE,
        pad_id=PAD_ID
    )

    # Generate training batch
    X, Y = get_batch(sp["train"])

    B, T = X.shape

    # Count trainable parameters
    num_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # Forward pass
    logits, weights = model(X)

    print("\n--- Base Model Information ---")

    print("Transformer blocks:", len(model.blocks))
    print(f"Trainable parameters: {num_params:,}")

    print("Input shape:", X.shape)
    print("Logits shape:", logits.shape)
    print("Last-layer attention:", weights.shape)

    # Verify independent transformer blocks
    assert len({
        id(block) for block in model.blocks
    }) == 4

    # Verify base model dimensions
    assert logits.shape == (B, T, VOCAB_SIZE)

    assert weights.shape == (B, 4, T, T)

    assert num_params == 204967

    print("\nArchitecture tests passed!")

    # Verify causal behaviour
    with torch.no_grad():

        sep = X[0].tolist().index(SEP_ID)

        prompt = X[:1, :sep + 1]

        prompt_logits, _ = model(prompt)

        torch.testing.assert_close(
            prompt_logits[0, -1],
            logits[0, sep],
            atol=1e-5,
            rtol=1e-5
        )

    print("Prompt consistency passed!")

    # Define masked cross-entropy loss
    criterion = nn.CrossEntropyLoss(
        ignore_index=PAD_ID
    )

    # Calculate loss
    loss = criterion(
        logits.reshape(-1, VOCAB_SIZE),
        Y.reshape(-1)
    )

    print("\n--- Loss Test ---")

    print(
        "Scored tokens:",
        Y.ne(PAD_ID).sum().item()
    )

    print(
        f"Untrained batch loss: {loss.item():.4f}"
    )

    # Calculate gradients
    loss.backward()

    # Verify gradient propagation
    for name, p in model.named_parameters():

        assert p.grad is not None, name

        assert torch.isfinite(p.grad).all(), name

    print("Gradient check passed!")

    # Define all experimental configurations
    experiments = {

        "base": {},

        "no_mask": {
            "causal": False
        },

        "no_pos": {
            "pos_type": "none"
        },

        "learned": {
            "pos_type": "learned"
        },

        "rope": {
            "pos_type": "rope"
        },

        "no_ffn": {
            "use_ffn": False
        },

        "one_head": {
            "n_heads": 1
        },

        "deep": {
            "n_layers": 8
        },

        "deep_noskip": {
            "n_layers": 8,
            "use_skip_norm": False
        }
    }

    print("\n--- All Architecture Configurations ---")

    print(
        f"{'Experiment':<16}"
        f"{'Layers':<10}"
        f"{'Heads':<10}"
        f"{'Parameters':<15}"
    )

    print("-" * 51)

    with torch.no_grad():

        for name, config in experiments.items():

            # Initialize experimental model
            test_model = NanoGPT(
                vocab_size=VOCAB_SIZE,
                pad_id=PAD_ID,
                **config #dictionary unpacking
            )

            # Forward pass on a small batch
            test_logits, test_weights = test_model(
                X[:4]
            )

            # Count trainable parameters
            params = sum(
                p.numel()
                for p in test_model.parameters()
                if p.requires_grad
            )

            layers = len(test_model.blocks)

            heads = (
                test_model.blocks[0]
                .attention.n_heads
            )

            print(
                f"{name:<16}"
                f"{layers:<10}"
                f"{heads:<10}"
                f"{params:<15,}"
            )

            # Verify model output dimensions
            assert test_logits.shape == (
                4, T, VOCAB_SIZE
            )

            # Verify attention dimensions
            assert test_weights.shape == (
                4, heads, T, T
            )

            # Verify correct positional mode
            expected_mode = config.get(
                "pos_type",
                "sinusoidal"
            )

            assert (
                test_model.embedding.pos_type
                == expected_mode
            )

            for block in test_model.blocks:

                assert (
                    block.attention.pos_type
                    == expected_mode
                )

            # Verify numerical stability
            assert torch.isfinite(test_logits).all()

    print("\nAll nine architecture tests passed!")

    # Verify compatibility with trained base model
    print("\n--- Checkpoint Compatibility Test ---")

    checkpoint = torch.load(
        "results/base/step_3000.pt",
        map_location="cpu",
        weights_only=True
    )

    saved_model = NanoGPT(
        **checkpoint["model_config"]
    )

    saved_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    saved_model.eval()

    with torch.no_grad():

        saved_logits, _ = saved_model(X[:4])

        assert saved_logits.shape == (
            4, T, VOCAB_SIZE
        )

        assert torch.isfinite(saved_logits).all()

    print("Original base checkpoint loaded successfully!")

    print("\nAll nanoGPT model tests passed!")