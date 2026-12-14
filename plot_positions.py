from pathlib import Path

import matplotlib.pyplot as plt

from embeddings import sinusoidal_positions


def plot_positions(pe):
    fig, (heat, waves) = plt.subplots(
        2, 1, figsize=(11, 6.5), sharex=True,
        height_ratios=[2, 1], layout="constrained"
    )

    # Transpose so the horizontal axis shows positions in both panels.
    image = heat.imshow(
        pe.T, aspect="auto", interpolation="nearest",
        cmap="RdBu_r", vmin=-1, vmax=1
    )
    heat.set_ylabel("Embedding dimension")
    heat.set_yticks([0, 8, 16, 24, 32, 40, 48, 56, 63])
    fig.colorbar(image, ax=[heat, waves], shrink=0.65,
                 ticks=[-1, -0.5, 0, 0.5, 1], label="Encoding value")

    # Each curve is one row of the heatmap.
    for dim, color in [(0, "#2563a6"), (16, "#c04722"), (32, "#007763")]:
        waves.plot(pe[:, dim], label=f"Dimension {dim}", color=color)

    waves.set_xlabel("Token position")
    waves.set_ylabel("Encoding value")
    waves.set_xticks([0, 16, 32, 48, 64, 80, 96, 112, 127])
    waves.set_ylim(-1.1, 1.1)
    waves.grid(alpha=0.2)
    waves.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1),
                 frameon=False)
    return fig


if __name__ == "__main__":
    pe = sinusoidal_positions(max_len=128, d_model=64).numpy()
    assert pe.shape == (128, 64)

    fig = plot_positions(pe)
    title = "Sinusoidal positional encoding"
    fig.suptitle(title, fontsize=16, weight="bold")

    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/positions.png", dpi=180)

    # A public clone can generate the plot without student_info.py.
    if Path("student_info.py").exists():
        from student_info import STUDENT_ID

        Path("submission").mkdir(exist_ok=True)
        fig.suptitle(f"{title}  |  Student ID {STUDENT_ID}",
                     fontsize=16, weight="bold")
        fig.savefig("submission/positions.png", dpi=180)

    plt.show()
