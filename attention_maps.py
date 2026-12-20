from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import load_model, greedy_batch
from student_info import STUDENT_ID

from tokenizer import (
    BOS_ID,
    SEP_ID,
    encode,
    itos,
    sp
)


# Output directories
RESULTS = Path("results/attention")
FIGURES = Path("figures")
SUBMISSION = Path("submission")

for folder in [RESULTS, FIGURES, SUBMISSION]:

    folder.mkdir(
        parents=True,
        exist_ok=True
    )


# Format individual tokens for visualization
def token_label(token_id):

    character = itos[token_id]

    if character == " ":
        return "␣"

    if character == "<bos>":
        return "BOS"

    if character == "<sep>":
        return "SEP"

    return character


# Extract final-layer attention
@torch.inference_mode()
def extract_attention(model, source):

    # Generate the model's actual greedy prediction
    prediction = greedy_batch(
        model,
        [source]
    )[0]

    if not prediction:

        raise ValueError(
            "Model generated an empty prediction."
        )

    # Construct prompt
    prompt = (
        [BOS_ID]
        + encode(source)
        + [SEP_ID]
    )

    # Encode generated answer
    answer = encode(prediction)

    # Full generated sequence
    sequence = prompt + answer

    ids = torch.tensor(
        [sequence],
        dtype=torch.long
    )

    # Obtain final-layer attention weights
    logits, weights = model(ids)

    # Separator predicts the first answer character
    start = len(prompt) - 1

    end = start + len(answer)

    # Verify that the aligned logits reproduce
    # the generated answer
    predicted_ids = (
        logits[0, start:end]
        .argmax(dim=-1)
        .tolist()
    )

    assert predicted_ids == answer

    # Shape: heads x answer length x sequence length
    all_heads = weights[0, :, start:end, :]

    # Average across four heads
    attention = all_heads.mean(dim=0)

    # Generate column labels
    columns = [
        token_label(token)
        for token in sequence
    ]

    # Generate row labels
    rows = list(prediction)

    return {
        "source": source,
        "prediction": prediction,
        "attention": attention.cpu().numpy(),
        "all_heads": all_heads.cpu(),
        "columns": columns,
        "rows": rows,
        "prompt_length": len(prompt)
    }


# Find the first incorrect output character
def first_mismatch(target, prediction):

    for i, (correct, generated) in enumerate(
        zip(target, prediction)
    ):

        if correct != generated:

            return i + 1, correct, generated

    if len(target) != len(prediction):

        i = min(len(target), len(prediction))

        correct = (
            target[i]
            if i < len(target)
            else "<eos>"
        )

        generated = (
            prediction[i]
            if i < len(prediction)
            else "<eos>"
        )

        return i + 1, correct, generated

    return None


# Print useful information for handwritten analysis
def print_analysis(data, target):

    prediction = data["prediction"]

    print("\nSource:", data["source"])
    print("Target:", target)
    print("Prediction:", prediction)

    print(
        "Prompt length:",
        data["prompt_length"]
    )

    mismatch = first_mismatch(
        target,
        prediction
    )

    if mismatch:

        row, correct, generated = mismatch

        print("First incorrect row:", row)
        print("Correct character:", correct)
        print("Generated character:", generated)

    else:

        print("Exact match: Yes")

    # Print strongest source-character attention
    print("\nStrongest source attention per answer row")

    attention = data["attention"]

    prompt_length = data["prompt_length"]

    for i, row in enumerate(attention):

        # Exclude BOS and SEP
        source_attention = row[
            1:prompt_length - 1
        ]

        index = int(
            np.argmax(source_attention)
        ) + 1

        character = data["columns"][index]

        print(
            f"Row {i + 1:2d} | "
            f"Output {data['rows'][i]} | "
            f"Source {character} | "
            f"Column {index + 1} | "
            f"Weight {row[index]:.4f}"
        )


# Draw one attention heatmap
def draw_map(ax, data, target):

    attention = data["attention"]

    image = ax.imshow(
        attention,
        cmap="viridis",
        aspect="auto",
        interpolation="nearest",
        vmin=0
    )

    # Label every character position
    labels = [
        f"{i + 1}\n{character}"
        for i, character in enumerate(
            data["columns"]
        )
    ]

    ax.set_xticks(
        np.arange(len(labels))
    )

    ax.set_xticklabels(
        labels,
        fontsize=8
    )

    ax.set_yticks(
        np.arange(len(data["rows"]))
    )

    ax.set_yticklabels(
        [
            f"{i + 1}. {character}"
            for i, character in enumerate(
                data["rows"]
            )
        ],
        fontsize=10
    )

    # Boundary between prompt and answer
    ax.axvline(
        data["prompt_length"] - 0.5,
        color="white",
        linestyle="--",
        linewidth=1.8
    )

    ax.set_xlabel(
        "Key position and character",
        fontsize=11
    )

    ax.set_ylabel(
        "Generated character",
        fontsize=11
    )

    ax.set_title(
        f"Source: {data['source']}\n"
        f"Target: {target}    |    "
        f"Prediction: {data['prediction']}",
        fontsize=12,
        pad=10
    )

    return image


# Save both GitHub and submission versions
def save_figure(fig, filename, title):

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold"
    )

    fig.savefig(
        FIGURES / f"{filename}.png",
        dpi=250,
        bbox_inches="tight"
    )

    fig.suptitle(
        f"{title} | Student ID: {STUDENT_ID}",
        fontsize=15,
        fontweight="bold"
    )

    fig.savefig(
        SUBMISSION / f"{filename}.png",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)


# Generate a single-example figure
def single_map(model, source, target, filename, title):

    data = extract_attention(
        model,
        source
    )

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    print_analysis(data, target)

    # Save raw attention weights
    torch.save(
        data["all_heads"],
        RESULTS / f"{filename}.pt"
    )

    np.save(
        RESULTS / f"{filename}.npy",
        data["attention"]
    )

    fig, ax = plt.subplots(
        figsize=(16, 6.5),
        layout="constrained"
    )

    image = draw_map(ax, data, target)

    fig.colorbar(
        image,
        ax=ax,
        shrink=0.8,
        label="Mean attention weight"
    )

    save_figure(
        fig,
        filename,
        title
    )


# Generate two correct examples for Part C
def correct_maps(model):

    examples = sp["test_in"][:2]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(16, 10),
        layout="constrained"
    )

    for i, (source, target) in enumerate(examples):

        data = extract_attention(
            model,
            source
        )

        assert data["prediction"] == target

        print("\n" + "=" * 60)
        print(f"Correct example {i + 1}")
        print("=" * 60)

        print_analysis(data, target)

        torch.save(
            data["all_heads"],
            RESULTS / f"correct_{i + 1}.pt"
        )

        np.save(
            RESULTS / f"correct_{i + 1}.npy",
            data["attention"]
        )

        image = draw_map(
            axes[i],
            data,
            target
        )

        fig.colorbar(
            image,
            ax=axes[i],
            shrink=0.8,
            label="Mean attention weight"
        )

    save_figure(
        fig,
        "C_correct_attention",
        "Part C - Correct Examples | Last Layer, Mean of 4 Heads"
    )


# Main program
if __name__ == "__main__":

    print("=" * 60)
    print(f"Student ID: {STUDENT_ID}")
    print("Attention Visualization - B3.3 and Part C")
    print("=" * 60)

    # Load the original trained base model
    base_model = load_model(
        Path("results/base")
    )

    # Load learned positional encoding model
    learned_model = load_model(
        Path("results/learned")
    )

    # Same incorrect example from A2
    source = "twenty eighth of december 1971"

    target = "1971-12-28"

    # Verify example belongs to test_long
    assert (source, target) in sp["test_long"]

    # B3.3 - Learned positional encoding
    single_map(
        learned_model,
        source,
        target,
        "B3_3_learned_attention",
        "B3.3 - Learned Positions | Last Layer, Mean of 4 Heads"
    )

    # Part C - Incorrect long example
    single_map(
        base_model,
        source,
        target,
        "C_wrong_attention",
        "Part C - Incorrect Example | Last Layer, Mean of 4 Heads"
    )

    # Part C - Two correct examples
    correct_maps(base_model)

    print("\nAll attention maps generated successfully!")
    print("Figures saved in figures/ and submission/")
    print("Attention weights saved in results/attention/")