import torch
from torch import nn

from block import TransformerBlock
from embeddings import InputEmbedding


# Complete decoder-only transformer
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
        use_skip_norm=True
    ):

        super().__init__()

        self.pad_id = pad_id

        # Token and positional embeddings
        self.embedding = InputEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_len=max_len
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
                use_skip_norm=use_skip_norm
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

        # Generate embeddings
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

    print("=" * 50)
    print(f"Student ID: {STUDENT_ID}")
    print("=" * 50)

    # Reproducibility
    torch.manual_seed(0)

    # Initialize model
    model = NanoGPT(
        vocab_size=VOCAB_SIZE,
        pad_id=PAD_ID
    )

    # Display complete architecture
    print("\n--- Model Architecture ---")
    print(model)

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

    print("\n--- Model Information ---")

    print("Transformer blocks:", len(model.blocks))
    print(f"Trainable parameters: {num_params:,}")

    print("Input shape:", X.shape)
    print("Logits shape:", logits.shape)
    print("Last-layer attention:", weights.shape)

    # Verify independent transformer blocks
    assert len({
        id(block) for block in model.blocks
    }) == 4

    # Verify output dimensions
    assert logits.shape == (B, T, VOCAB_SIZE)

    assert weights.shape == (B, 4, T, T)

    print("\nArchitecture tests passed!")

    # Verify causal behaviour across all four layers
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

    # Verify all gradients exist and are finite
    for name, p in model.named_parameters():

        assert p.grad is not None, name

        assert torch.isfinite(p.grad).all(), name

    print("\nGradient check passed!")

    print("\nAll nanoGPT model tests passed!")