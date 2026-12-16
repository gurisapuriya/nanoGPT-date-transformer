import csv
from pathlib import Path

import matplotlib.pyplot as plt

from student_info import STUDENT_ID


# Results directory
ROOT = Path("results")


# Experiment names and display labels
EXPERIMENTS = {

    "base": "Base (Sin/Cos)",
    "no_mask": "No Mask",
    "no_pos": "No Pos",
    "learned": "Learned",
    "rope": "RoPE",
    "no_ffn": "No FFN",
    "one_head": "One Head",
    "deep": "Deep",
    "deep_noskip": "Deep No Skip"
}


# Distinct colours for each experiment
COLORS = {

    "base": "#111827",
    "no_mask": "#DC2626",
    "no_pos": "#059669",
    "learned": "#9333EA",
    "rope": "#2563EB",
    "no_ffn": "#EA580C",
    "one_head": "#0891B2",
    "deep": "#DB2777",
    "deep_noskip": "#854D0E"
}


# Different line styles for readability
STYLES = {

    "base": "-",
    "no_mask": "--",
    "no_pos": "-",
    "learned": "-.",
    "rope": "-",
    "no_ffn": ":",
    "one_head": "--",
    "deep": "-.",
    "deep_noskip": "-"
}


# Load recorded training history
def load_history(experiment):

    path = ROOT / experiment / "history.csv"

    if not path.exists():

        raise FileNotFoundError(
            f"Missing history file: {path}"
        )

    steps = []
    losses = []

    with path.open("r") as file:

        reader = csv.DictReader(file)

        for row in reader:

            steps.append(
                int(row["step"])
            )

            losses.append(
                float(row["loss"])
            )

    # Verify complete training run
    assert steps == list(range(1, 3001))

    assert all(loss > 0 for loss in losses)

    return steps, losses


# Plot all experimental training curves
def plot_experiments():

    fig, ax = plt.subplots(
        figsize=(13, 6.5),
        layout="constrained"
    )

    # Load and plot each experiment
    for name, label in EXPERIMENTS.items():

        steps, losses = load_history(name)

        ax.plot(
            steps,
            losses,
            label=label,
            color=COLORS[name],
            linestyle=STYLES[name],
            linewidth=1.5,
            alpha=0.9
        )

        print(
            f"{name:<15} "
            f"Steps: {len(steps)} | "
            f"Final loss: {losses[-1]:.6f}"
        )

    # Logarithmic loss scale
    ax.set_yscale("log")

    # Axis labels
    ax.set_xlabel(
        "Training Step",
        fontsize=13
    )

    ax.set_ylabel(
        "Cross-Entropy Loss (Log Scale)",
        fontsize=13
    )

    ax.set_xlim(0, 3000)

    # Grid
    ax.grid(
        True,
        which="major",
        linestyle="--",
        alpha=0.3
    )

    # Remove unnecessary borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        fontsize=11,
        frameon=False
    )

    # Create output directories
    Path("figures").mkdir(exist_ok=True)

    Path("submission").mkdir(exist_ok=True)

    # Save GitHub version
    ax.set_title(
        "Training Loss Comparison Across Nine Transformer Configurations",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    fig.savefig(
        "figures/ablation_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Save course submission version
    ax.set_title(
        "Part B2 - Training Loss Comparison"
        f" | Student ID: {STUDENT_ID}",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    fig.savefig(
        "submission/ablation_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nAll nine training curves plotted successfully!")

    print("Saved: figures/ablation_loss.png")
    print("Saved: submission/ablation_loss.png")

    plt.show()


# Main program
if __name__ == "__main__":

    print("=" * 60)
    print(f"Student ID: {STUDENT_ID}")
    print("Part B2 - Training Loss Comparison")
    print("=" * 60)

    plot_experiments()