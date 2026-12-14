"""Part A: run from the NanoGPT directory with python evaluate.py."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

from model import NanoGPT
from student_info import STUDENT_ID
from tokenizer import BOS_ID, EOS_ID, SEP_ID, decode, encode, sp, vocab

RUN = Path("results/base")
MAX_NEW = 48


def load_model(run=RUN, step=3000):
    checkpoint = torch.load(run / f"step_{step}.pt", map_location="cpu",
                            weights_only=True)
    if checkpoint["step"] != step or checkpoint["vocab"] != vocab:
        raise ValueError("Checkpoint step or vocabulary mismatch")
    model = NanoGPT(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


@torch.inference_mode()
def greedy_batch(model, sources, max_new=MAX_NEW):
    """Decode a batch of equal-length prompts. No targets enter this function."""
    prompts = [[BOS_ID] + encode(source) + [SEP_ID] for source in sources]
    ids = torch.tensor(prompts, dtype=torch.long)
    start = ids.size(1)
    finished = torch.zeros(len(sources), dtype=torch.bool)

    for _ in range(max_new):
        logits, _ = model(ids)
        # The last input position predicts the next character.
        next_ids = logits[:, -1, :].argmax(dim=-1)
        next_ids[finished] = EOS_ID
        ids = torch.cat([ids, next_ids[:, None]], dim=1)
        finished |= next_ids.eq(EOS_ID)
        if finished.all():
            break

    outputs = []
    for tokens in ids[:, start:].tolist():
        if EOS_ID in tokens:
            tokens = tokens[:tokens.index(EOS_ID)]
        outputs.append(decode(tokens))
    return outputs


def evaluate_split(model, pairs, batch_size=64):
    # Group by prompt length so the last column is never a padding position.
    groups = defaultdict(list)
    for i, (source, _) in enumerate(pairs):
        groups[len(source)].append(i)

    # Put predictions back in the original order for Parts C and D.
    predictions = [None] * len(pairs)
    for indices in groups.values():
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            sources = [pairs[i][0] for i in batch]
            for i, text in zip(batch, greedy_batch(model, sources), strict=True):
                predictions[i] = text

    return [
        (source, target, output, output == target)
        for (source, target), output in zip(pairs, predictions, strict=True)
    ]


def main():
    print(f"Student ID: {STUDENT_ID}")
    model = load_model()
    summary = json.loads((RUN / "summary.json").read_text())
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    longest = max(len(encode(s)) + len(encode(t)) + 3 for s, t in sp["train"])
    print("Task 0 | Date words to ISO date | Base | Greedy")
    print(f"Parameters: {count:,}    Final training loss: {summary['final_training_loss']:.6f}")
    print(f"Longest full training sequence: {longest} tokens")

    results = {"step": 3000, "decoder": "greedy", "max_new_tokens": MAX_NEW,
               "longest_train_tokens": longest}
    wrong = []
    for split in ("test_in", "test_long"):
        rows = evaluate_split(model, sp[split])
        if split == "test_long":
            wrong = [row for row in rows if not row[3]]
        correct = sum(row[3] for row in rows)
        accuracy = correct / len(rows)
        results[split] = {"correct": correct, "total": len(rows), "accuracy": accuracy}
        print(f"{split:9}  {correct:4}/{len(rows)}  ({accuracy:.2%})")

        with (RUN / f"{split}_predictions.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["source", "target", "output", "exact_match"])
            writer.writerows(rows)

    (RUN / "evaluation.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrong test_long examples (showing {min(3, len(wrong))})")
    print(f"{'Source':<33} {'Target':<12} Model output")
    for source, target, output, _ in wrong[:3]:
        print(f"{source:<33} {target:<12} {output or '<empty>'}")


if __name__ == "__main__":
    main()
