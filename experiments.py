import argparse
import csv
import json
import math

from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from model import NanoGPT
from data import get_batch
from evaluate import evaluate_split, MAX_NEW
from student_info import STUDENT_ID

from tokenizer import (
    PAD_ID,
    TASK,
    VOCAB_SIZE,
    vocab,
    sp
)

from train import (
    MODEL,
    SEED,
    STEPS,
    WARMUP,
    PEAK_LR,
    BATCH_SIZE,
    CLIP,
    learning_rate
)


# Results directory
ROOT = Path("results")


# Experimental configurations
EXPERIMENTS = {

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


# Save JSON results
def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=4)
    )


# Read JSON results
def load_json(path):

    return json.loads(path.read_text())


# Train a single experiment
def train_experiment(name, changes):

    run_dir = ROOT / name

    checkpoint_path = (
        run_dir / f"step_{STEPS}.pt"
    )

    summary_path = run_dir / "summary.json"

    # Skip previously completed training
    if checkpoint_path.exists() and summary_path.exists():

        print(f"{name} already trained. Skipping.")

        return

    # Protect incomplete or existing results
    if run_dir.exists() and any(run_dir.iterdir()):

        raise FileExistsError(
            f"Partial results found in {run_dir}. "
            "Move that folder aside before restarting."
        )

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)
    print(f"Training experiment: {name}")
    print("=" * 60)

    # Reproduce the base model's minibatch RNG state
    torch.manual_seed(SEED)

    reference_model = NanoGPT(**MODEL)

    sampling_state = torch.get_rng_state()

    del reference_model

    # Reset seed before initializing the experiment
    torch.manual_seed(SEED)

    # Combine base configuration with experiment changes
    config = {
        **MODEL,
        "pos_type": "sinusoidal",
        **changes
    }

    # Initialize new model
    model = NanoGPT(**config)

    model.train()

    # Match base model minibatch sampling order
    torch.set_rng_state(sampling_state)

    # Count trainable parameters
    num_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Parameters: {num_params:,}")
    print(f"Training steps: {STEPS}")

    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=PEAK_LR,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01
    )

    # Masked cross-entropy loss
    criterion = nn.CrossEntropyLoss(
        ignore_index=PAD_ID
    )

    # Save experiment configuration
    settings = {

        "run": name,
        "task": TASK,
        "seed": SEED,
        "split_seed": 0,
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "peak_lr": PEAK_LR,
        "warmup": WARMUP,
        "clip_norm": CLIP,

        "optimizer": "AdamW",
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 0.01,

        "schedule": "Linear warmup and linear decay",

        "model": config,
        "parameters": num_params,
        "positions": config["pos_type"],

        "normalization": (
            "post-norm"
            if config["use_skip_norm"]
            else "none"
        ),

        "activation": (
            "ReLU"
            if config["use_ffn"]
            else None
        ),

        "device": "cpu",
        "vocab": vocab,
        "torch_version": str(torch.__version__),
        "threads": torch.get_num_threads()
    }

    save_json(
        run_dir / "settings.json",
        settings
    )

    # Start training timer
    start_time = perf_counter()

    history_path = run_dir / "history.csv"

    # Record training history
    with history_path.open(
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "step",
            "learning_rate",
            "loss"
        ])

        # Main training loop
        for step in range(1, STEPS + 1):

            # Update learning rate
            lr = learning_rate(step)

            for group in optimizer.param_groups:

                group["lr"] = lr

            # Generate training batch
            X, Y = get_batch(
                sp["train"],
                BATCH_SIZE
            )

            # Clear existing gradients
            optimizer.zero_grad(
                set_to_none=True
            )

            # Forward pass
            logits, _ = model(X)

            # Calculate masked loss
            loss = criterion(
                logits.reshape(-1, VOCAB_SIZE),
                Y.reshape(-1)
            )

            loss_value = loss.item()

            # Check numerical stability
            if not math.isfinite(loss_value):

                raise FloatingPointError(
                    f"Invalid loss in {name} "
                    f"at step {step}"
                )

            # Backpropagation
            loss.backward()

            # Gradient clipping
            nn.utils.clip_grad_norm_(
                model.parameters(),
                CLIP,
                error_if_nonfinite=True
            )

            # Update parameters
            optimizer.step()

            # Record progress
            writer.writerow([
                step,
                lr,
                loss_value
            ])

            # Display training progress
            if step == 1 or step % 500 == 0:

                file.flush()

                print(
                    f"Step {step:4d} | "
                    f"LR {lr:.8f} | "
                    f"Loss {loss_value:.6f}",
                    flush=True
                )

    # Save trained checkpoint
    torch.save(
        {
            "step": STEPS,
            "run": name,
            "model_config": config,
            "vocab": vocab,
            "model_state_dict": model.state_dict()
        },
        checkpoint_path
    )

    # Calculate training time
    minutes = (
        perf_counter() - start_time
    ) / 60

    # Save final training summary
    summary = {
        "final_training_loss": loss_value,
        "minutes": minutes,
        "parameters": num_params
    }

    save_json(
        summary_path,
        summary
    )

    print(f"\nTraining completed: {name}")

    print(
        f"Final training loss: {loss_value:.6f}"
    )

    print(
        f"Training time: {minutes:.2f} minutes"
    )


# Evaluate a trained experiment
def evaluate_experiment(name):

    run_dir = ROOT / name

    evaluation_path = run_dir / "evaluation.json"

    # Skip completed evaluations
    if evaluation_path.exists():

        print(f"{name} already evaluated. Skipping.")

        return

    print(f"\nEvaluating {name}...")

    # Load trained checkpoint
    checkpoint = torch.load(
        run_dir / f"step_{STEPS}.pt",
        map_location="cpu",
        weights_only=True
    )

    # Verify checkpoint compatibility
    assert checkpoint["vocab"] == vocab
    assert checkpoint["step"] == STEPS

    # Reconstruct trained architecture
    model = NanoGPT(
        **checkpoint["model_config"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    results = {

        "step": STEPS,
        "decoder": "greedy",
        "max_new_tokens": MAX_NEW,

        "longest_train_tokens": max(
            len(source) + len(target) + 3
            for source, target in sp["train"]
        )
    }

    # Evaluate both test datasets
    for split in ["test_in", "test_long"]:

        rows = evaluate_split(
            model,
            sp[split]
        )

        correct = sum(
            row[3] for row in rows
        )

        accuracy = correct / len(rows)

        results[split] = {

            "correct": correct,
            "total": len(rows),
            "accuracy": accuracy
        }

        print(
            f"{split:<12} "
            f"{correct}/{len(rows)} "
            f"({accuracy:.2%})"
        )

        # Save individual predictions
        prediction_path = (
            run_dir / f"{split}_predictions.csv"
        )

        with prediction_path.open(
            "w",
            newline=""
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "source",
                "target",
                "output",
                "exact_match"
            ])

            writer.writerows(rows)

    # Save evaluation results
    save_json(
        evaluation_path,
        results
    )

    print(f"Evaluation completed: {name}")


# Display all available experimental results
def print_results():

    print("\n" + "=" * 75)

    print(f"Student ID: {STUDENT_ID}")

    print("Task 0 - Date Words to ISO Date")

    print("Part B2 - Architectural Ablation Results")

    print("=" * 75)

    print(
        f"{'Experiment':<16}"
        f"{'Final Loss':<15}"
        f"{'Test In':<13}"
        f"{'Test Long':<14}"
        f"{'Minutes':<10}"
    )

    print("-" * 75)

    names = [
        "base",
        *EXPERIMENTS.keys()
    ]

    for name in names:

        run_dir = ROOT / name

        summary_path = run_dir / "summary.json"

        evaluation_path = run_dir / "evaluation.json"

        if not (
            summary_path.exists()
            and evaluation_path.exists()
        ):

            print(f"{name:<16} Pending")

            continue

        summary = load_json(summary_path)

        evaluation = load_json(evaluation_path)

        loss = summary["final_training_loss"]

        minutes = summary["minutes"]

        test_in = evaluation["test_in"]["accuracy"]

        test_long = evaluation["test_long"]["accuracy"]

        print(
            f"{name:<16}"
            f"{loss:<15.6f}"
            f"{test_in:<13.2%}"
            f"{test_long:<14.2%}"
            f"{minutes:<10.2f}"
        )

    print("=" * 75)


# Main program
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        action="store_true",
        help="Train and evaluate all experiments"
    )

    parser.add_argument(
        "--only",
        choices=list(EXPERIMENTS.keys()),
        help="Run one specific experiment"
    )

    args = parser.parse_args()

    print(f"Student ID: {STUDENT_ID}")

    if args.train:

        if args.only:

            selected = [args.only]

        else:

            selected = list(EXPERIMENTS.keys())

        for name in selected:

            train_experiment(
                name,
                EXPERIMENTS[name]
            )

            evaluate_experiment(name)

        print("\nSelected experiments completed!")

    print_results()