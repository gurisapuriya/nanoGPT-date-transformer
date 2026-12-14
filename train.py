"""Run python train.py to preview the schedule. Add --train for the base run."""
import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from data import get_batch
from model import NanoGPT
from student_info import STUDENT_ID
from tokenizer import PAD_ID, TASK, VOCAB_SIZE, sp, vocab


SEED = 0
STEPS = 3000
WARMUP = 200
PEAK_LR = 1e-3
BATCH_SIZE = 64
CLIP = 1.0
SAVE_EARLY = 300
RUN = Path("results/base")

MODEL = dict(vocab_size=VOCAB_SIZE, pad_id=PAD_ID, d_model=64, n_heads=4,
             d_ff=256, n_layers=4, max_len=128, causal=True,
             use_ffn=True, use_skip_norm=True)


def learning_rate(step):
    """One-based update number. The rate reaches zero after the final update."""
    if step <= WARMUP:
        return PEAK_LR * step / WARMUP
    return PEAK_LR * (STEPS + 1 - step) / (STEPS + 1 - WARMUP)


def save_plot(steps, values, name, title, ylabel):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    ax.plot(steps, values, color="#165b88", linewidth=1.3)
    ax.set(xlabel="Training step", ylabel=ylabel, xlim=(0, STEPS))
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    if name == "learning_rate":
        ax.set_ylim(0, PEAK_LR * 1.18)
        ax.axvline(WARMUP, color="#aa4824", linestyle="--", alpha=0.7)
        ax.scatter([WARMUP], [PEAK_LR], color="#aa4824", zorder=3)
        ax.annotate(f"Peak {PEAK_LR:g} at step {WARMUP}", (WARMUP, PEAK_LR),
                    xytext=(10, 6), textcoords="offset points", color="#963c1d")

    # Keep the public figure separate from the ID-labelled course copy.
    for folder, suffix in [("figures", ""), ("submission", f"  |  Student ID {STUDENT_ID}")]:
        Path(folder).mkdir(exist_ok=True)
        ax.set_title(title + suffix, pad=12, weight="bold")
        fig.savefig(Path(folder) / f"{name}.png", dpi=180)
    plt.close(fig)


def train():
    if TASK != 0:
        raise ValueError("This base run is configured for task 0.")
    if RUN.exists() and any(RUN.iterdir()):
        raise FileExistsError(f"Preserve the existing {RUN} folder before rerunning.")
    RUN.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    model = NanoGPT(**MODEL)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR,
                                  betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    settings = dict(run="base", task=TASK, seed=SEED, split_seed=0, steps=STEPS,
                    batch_size=BATCH_SIZE, peak_lr=PEAK_LR, warmup=WARMUP,
                    schedule="linear warmup, linear decay to zero at steps + 1",
                    clip_norm=CLIP, early_checkpoint=SAVE_EARLY, optimizer="AdamW",
                    betas=[0.9, 0.999], eps=1e-8, weight_decay=0.01,
                    model=MODEL, positions="sinusoidal", activation="ReLU",
                    normalization="post-norm", parameters=count, vocab=vocab,
                    device="cpu", torch_version=str(torch.__version__),
                    threads=torch.get_num_threads())
    (RUN / "settings.json").write_text(json.dumps(settings, indent=2))
    print(f"Base model | {count:,} parameters | {STEPS} steps on CPU")

    losses = []
    start = perf_counter()
    with (RUN / "history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "learning_rate", "loss"])
        for step in range(1, STEPS + 1):
            lr = learning_rate(step)
            for group in optimizer.param_groups:
                group["lr"] = lr

            X, Y = get_batch(sp["train"], BATCH_SIZE)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(X)
            loss = criterion(logits.reshape(-1, VOCAB_SIZE), Y.reshape(-1))
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Invalid loss at step {step}")

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
            optimizer.step()

            losses.append(value)
            writer.writerow([step, lr, value])
            if step == 1 or step % 100 == 0 or step == STEPS:
                file.flush()
                print(f"Step {step:4d} | lr {lr:.8f} | loss {value:.6f}", flush=True)

            # Save after the update so step 300 contains exactly 300 updates.
            if step in (SAVE_EARLY, STEPS):
                torch.save({"step": step, "model_config": MODEL, "vocab": vocab,
                            "model_state_dict": model.state_dict()},
                           RUN / f"step_{step}.pt")

    minutes = (perf_counter() - start) / 60
    summary = dict(final_training_loss=losses[-1], minutes=minutes, parameters=count)
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2))
    save_plot(range(1, STEPS + 1), losses, "base_loss",
              "Base model training loss", "Cross-entropy loss")
    print(f"Final batch loss {losses[-1]:.6f} | {minutes:.2f} minutes")
    print("Saved training results to", RUN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Run base training")
    args = parser.parse_args()
    print(f"Student ID: {STUDENT_ID}")
    if args.train:
        train()
    else:
        steps = range(1, STEPS + 1)
        save_plot(steps, [learning_rate(s) for s in steps], "learning_rate",
                  "Base model learning rate", "Learning rate")
        print("Preview saved to figures/learning_rate.png and submission/learning_rate.png")
        print("No training performed. Run python train.py --train to begin.")
