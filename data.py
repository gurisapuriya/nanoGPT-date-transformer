import torch
from torch.nn.utils.rnn import pad_sequence

from student_info import STUDENT_ID
from tokenizer import (
    BOS_ID,
    SEP_ID,
    EOS_ID,
    PAD_ID,
    encode,
    decode,
    sp
)


# Prepare one training example
def prepare_example(source, target):

    # Construct prompt and answer
    prompt = [BOS_ID] + encode(source) + [SEP_ID]
    answer = encode(target) + [EOS_ID]

    # Construct full sequence and masked labels
    tokens = prompt + answer
    labels = [PAD_ID] * len(prompt) + answer

    # Shift for next-token prediction
    x = torch.tensor(tokens[:-1], dtype=torch.long)
    y = torch.tensor(labels[1:], dtype=torch.long)

    return x, y


# Generate a random batch
def get_batch(dataset, batch_size=64):

    # Randomly sample examples
    indices = torch.randint(len(dataset), (batch_size,))

    examples = [
        prepare_example(*dataset[i])
        for i in indices.tolist()
    ]

    # Separate inputs and labels
    xs, ys = zip(*examples)

    # Pad variable-length sequences
    X = pad_sequence(
        xs,
        batch_first=True,
        padding_value=PAD_ID
    )

    Y = pad_sequence(
        ys,
        batch_first=True,
        padding_value=PAD_ID
    )

    return X, Y


# Test data preparation
if __name__ == "__main__":

    print("=" * 50)
    print(f"Student ID: {STUDENT_ID}")
    print("=" * 50)

    torch.manual_seed(0)

    # Test a single example
    source = "sixth of may 1928"
    target = "1928-05-06"

    x, y = prepare_example(source, target)

    print("\n--- Single Example ---")

    print("Input tensor:", x)
    print("Label tensor:", y)

    print("\nDecoded input:")
    print(decode(x.tolist()))

    print("\nDecoded labels:")
    print(decode(y.tolist()))

    print("\nInput shape:", x.shape)
    print("Label shape:", y.shape)

    # Find separator position
    sep = x.tolist().index(SEP_ID)

    print("\nSEP index:", sep)
    print("Scored labels:", decode(y[sep:].tolist()))

    # Verify prompt masking
    assert (y[:sep] == PAD_ID).all()
    assert y[sep:].tolist() == encode(target) + [EOS_ID]

    print("\nLoss masking test passed!")

    # Test batch generation
    X, Y = get_batch(sp["train"])

    print("\n--- Batch Test ---")

    print("Input batch shape:", X.shape)
    print("Label batch shape:", Y.shape)

    # Count supervised tokens
    scored_tokens = (Y != PAD_ID).sum(dim=1)

    print(
        "Scored tokens per example:",
        scored_tokens.unique().tolist()
    )

    # Verify batch consistency
    assert X.shape == Y.shape
    assert X.shape[0] == 64
    assert (scored_tokens == 11).all()

    print("\nBatch tests passed!")