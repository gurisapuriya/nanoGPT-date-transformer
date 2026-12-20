"""Part D. Place beside evaluate.py and run from the NanoGPT folder.

python decoding.py d1      # comparison table for the final base model
python decoding.py d2      # five raw logits for the handwritten calculation
python decoding.py d3      # two token traces for the step-300 checkpoint
python decoding.py         # all three in order
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from evaluate import MAX_NEW, greedy_batch, load_model
from student_info import STUDENT_ID
from tokenizer import BOS_ID, EOS_ID, SEP_ID, decode, encode, itos, sp

OUT = Path("results/decoding")
SEED = 0
N = 200
SPLITS = ("test_in", "test_long")
DATA = [(split, i, src, tgt) for split in SPLITS
        for i, (src, tgt) in enumerate(sp[split][:N], 1)]


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n")


def prompt(source):
    return [BOS_ID] + encode(source) + [SEP_ID]


def batches():
    # Equal-length prompts mean no padding after <sep>. Keep original indices.
    groups = defaultdict(list)
    for index, (_, _, source, _) in enumerate(DATA):
        groups[len(source)].append(index)
    for indices in groups.values():
        for start in range(0, len(indices), 32):
            batch = indices[start:start + 32]
            yield batch, [DATA[i][2] for i in batch]


def text(tokens):
    if EOS_ID in tokens:
        tokens = tokens[:tokens.index(EOS_ID)]
    return decode(tokens)


def distribution(logits, temperature, rule=None):
    """Apply exactly one optional filter after temperature and softmax."""
    probs = (logits / temperature).softmax(dim=-1)
    if rule is None:
        return probs
    if rule == "top-k":
        values, indices = probs.topk(3, dim=-1)
        kept = torch.zeros_like(probs).scatter(1, indices, values)
    elif rule == "top-p":
        values, indices = probs.sort(dim=-1, descending=True)
        # Keep the first token that brings cumulative probability to 0.9.
        before = torch.zeros_like(values)
        before[:, 1:] = values.cumsum(dim=-1)[:, :-1]
        kept = torch.zeros_like(probs).scatter(1, indices, values * (before < 0.9))
    elif rule == "min-p":
        kept = probs * (probs >= 0.1 * probs.amax(dim=-1, keepdim=True))
    else:
        raise ValueError(rule)
    return kept / kept.sum(dim=-1, keepdim=True)


@torch.inference_mode()
def sample(model, sources, temperature, rule, rng):
    ids = torch.tensor([prompt(s) for s in sources])
    start = ids.size(1)
    done = torch.zeros(len(sources), dtype=torch.bool)
    for _ in range(MAX_NEW):
        logits = model(ids)[0][:, -1]
        probs = distribution(logits, temperature, rule)
        token = torch.multinomial(probs, 1, generator=rng).squeeze(1)
        token[done] = EOS_ID
        ids = torch.cat((ids, token[:, None]), dim=1)
        done |= token.eq(EOS_ID)
        if done.all():
            break
    return [text(row) for row in ids[:, start:].tolist()]


@torch.inference_mode()
def beam(model, sources, width, alpha=0.0):
    """Return generated token lists. Scores include EOS, exclude the prompt.

    Rank by sum(log probabilities) / generated_length**alpha. Store completed
    answers separately. The best live prefix may still beat an earlier EOS.
    """
    ids = torch.tensor([prompt(s) for s in sources])[:, None, :]
    start = ids.size(-1)
    active = list(range(len(sources)))
    totals = torch.zeros(len(sources), 1)
    best = [-math.inf] * len(sources)
    answers = [None] * len(sources)

    for length in range(1, MAX_NEW + 1):
        b, k, t = ids.shape
        logits = model(ids.reshape(b * k, t))[0][:, -1]
        logp = logits.log_softmax(-1).reshape(b, k, -1)
        vocab_size = logp.size(-1)
        scores = totals[:, :, None] + logp
        flat = scores.flatten(1)
        # An EOS can finish a path if it is among this step's top choices.
        if width == 1:
            top = flat.argmax(1, keepdim=True)  # same tie rule as greedy
        else:
            top = flat.topk(width, dim=1).indices
        ends = top.remainder(vocab_size).eq(EOS_ID)
        for row, rank in ends.nonzero().tolist():
            j = top[row, rank].item()
            i = active[row]
            score = flat[row, j].item() / length**alpha
            if score > best[i]:
                best[i] = score
                answers[i] = ids[row, j // vocab_size, start:].tolist() + [EOS_ID]

        # Retain the best unfinished paths. EOS paths cannot be expanded.
        scores[:, :, EOS_ID] = -torch.inf
        if width == 1:
            choice = flat.argmax(1, keepdim=True)
            totals = flat.gather(1, choice)
        else:
            totals, choice = flat.topk(width, dim=1)
        parent = choice // vocab_size
        token = choice % vocab_size
        previous = ids[torch.arange(b)[:, None], parent]
        ids = torch.cat((previous, token[:, :, None]), dim=-1)

        keep = []
        for row, i in enumerate(active):
            if width == 1 and answers[i] is not None:
                continue
            # Future log probabilities cannot be positive. For alpha >= 0
            # the most optimistic possible denominator is MAX_NEW**alpha.
            upper_bound = totals[row, 0].item() / MAX_NEW**alpha
            if best[i] >= upper_bound:
                continue
            if length == MAX_NEW:
                answers[i] = ids[row, 0, start:].tolist()
            else:
                keep.append(row)
        if not keep:
            break
        active = [active[row] for row in keep]
        ids, totals = ids[keep], totals[keep]
    return answers


def run_decoder(fn):
    preds = [None] * len(DATA)
    for batch, sources in batches():
        for index, output in zip(batch, fn(sources), strict=True):
            preds[index] = output
    return preds


def d1(model):
    print("D1 | Base model, step 3000 | Checking beam width 1 ...", flush=True)
    greedy = run_decoder(lambda src: greedy_batch(model, src))

    def beam_outputs(width, alpha=0.0):
        return run_decoder(lambda src: [text(x) for x in beam(model, src, width, alpha)])

    assert beam_outputs(1) == greedy, "Beam width 1 must match greedy on every example"
    predictions = {"Greedy": greedy}
    for width, alpha in [(2, 0.0), (3, 0.0), (5, 0.0), (3, 0.6)]:
        label = f"Beam k={width}" + (" alpha=0.6" if alpha else "")
        print("Running", label, flush=True)
        predictions[label] = beam_outputs(width, alpha)
    for temp, rule in [(0.5, None), (1.0, None), (1.5, None), (1.5, "top-k"),
                       (1.5, "top-p"), (1.5, "min-p")]:
        suffix = {None: "", "top-k": " top-k=3", "top-p": " top-p=0.9",
                  "min-p": " min-p=0.1"}[rule]
        label = f"Sample T={temp}" + suffix
        print("Running", label, flush=True)
        rng = torch.Generator().manual_seed(SEED)
        predictions[label] = run_decoder(lambda src: sample(model, src, temp, rule, rng))

    with (OUT / "d1_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "index", "source", "target", *predictions])
        for i, row in enumerate(DATA):
            writer.writerow([*row, *(p[i] for p in predictions.values())])

    lines = [f"Student ID: {STUDENT_ID}", "D1 | Task 0 | Base step 3000 | Exact match | Seed 0",
             "Beam k=1 matched greedy on all 400 examples.",
             f"{'Decoder':<26}{'test_in':>10}{'test_long':>12}{'Correct':>11}{'Overall':>10}",
             "-" * 69]
    counts = {}
    for name, preds in predictions.items():
        hits = [p == row[3] for p, row in zip(preds, DATA, strict=True)]
        a, b = sum(hits[:N]), sum(hits[N:])
        counts[name] = {"test_in": a, "test_long": b, "total_correct": a+b,
                        "accuracy": (a+b)/len(DATA)}
        lines.append(f"{name:<26}{a/N:>10.2%}{b/N:>12.2%}{str(a+b)+'/400':>11}{(a+b)/400:>10.2%}")
    table = "\n".join(lines)
    print("\n" + table)
    (OUT / "d1_table.txt").write_text(table + "\n")
    save_json("d1_results.json", {"step": 3000, "seed_per_sampler": SEED,
              "first_per_split": N, "max_new": MAX_NEW, "batch_size": 32,
              "length_penalty": "sum(logp)/length**alpha, EOS included, default alpha 0",
              "beam_1_equals_greedy": True, "results": counts})
    if counts["Beam k=3"]["accuracy"] < counts["Greedy"]["accuracy"]:
        print("Check the beam search stopping and completed paths. Beam 3 scored below greedy.")


@torch.inference_mode()
def d2(model):
    # Least sure = smallest maximum full-vocabulary probability at T=1.
    # Follow greedy prefixes, never adding the gold target to the input.
    lowest = math.inf
    for batch, sources in batches():
        ids = torch.tensor([prompt(s) for s in sources])
        start = ids.size(1)
        done = torch.zeros(len(batch), dtype=torch.bool)
        for step in range(1, MAX_NEW + 1):
            logits = model(ids)[0][:, -1]
            confidence, token = logits.softmax(-1).max(1)
            confidence[done] = math.inf
            row = confidence.argmin().item()
            if confidence[row].item() < lowest:
                lowest = confidence[row].item()
                split, index, source, target = DATA[batch[row]]
                vals, idx = logits[row].topk(5)
                result = {"step": 3000, "split": split, "index": index, "source": source,
                          "target": target, "answer_step": step,
                          "generated_prefix": decode(ids[row, start:].tolist()),
                          "full_vocab_pmax": lowest,
                          "top5": [(itos[i], v) for i, v in zip(idx.tolist(), vals.tolist())]}
            token[done] = EOS_ID
            ids = torch.cat((ids, token[:, None]), dim=1)
            done |= token.eq(EOS_ID)
            if done.all():
                break
    save_json("d2_logits.json", result)
    print(f"\nStudent ID: {STUDENT_ID}\nD2 | Base step 3000 | Least confident greedy step")
    for key, value in result.items():
        if key != "top5":
            print(f"{key}: {value!r}")
    print("Character    Raw logit")
    for char, value in result["top5"]:
        print(f"{char!r:<10} {value:12.8f}")


@torch.inference_mode()
def trace(model, source, tokens):
    # Re-score the model's own output, one log probability per generated token.
    prefix = prompt(source)
    ids = torch.tensor([prefix + tokens[:-1]])
    logits = model(ids)[0][0, len(prefix)-1:]
    logp = logits.log_softmax(-1)
    return [(itos[t], logp[j, t].item()) for j, t in enumerate(tokens)]


@torch.inference_mode()
def d3(model):
    choices = []
    for batch, sources in batches():
        greedy = beam(model, sources, 1)
        wider = beam(model, sources, 3)
        assert [text(g) for g in greedy] == greedy_batch(model, sources)
        for i, g, b in zip(batch, greedy, wider, strict=True):
            if text(g) == text(b) or g[-1] != EOS_ID or b[-1] != EOS_ID:
                continue
            split, index, source, target = DATA[i]
            gt, bt = trace(model, source, g), trace(model, source, b)
            j = next(k for k, (x, y) in enumerate(zip(g, b)) if x != y)
            gain = sum(v for _, v in bt) - sum(v for _, v in gt)
            if gain <= 1e-5 or gt[j][1] <= bt[j][1]:
                continue
            data = {"step": 300, "split": split, "index": index, "source": source,
                    "target": target, "greedy": text(g), "beam_k3": text(b),
                    "first_difference": j+1, "greedy_logp": gt, "beam_logp": bt}
            # Prefer a correct beam answer and a clear difference in totals.
            priority = (text(b) == target, EOS_ID not in (g[j], b[j]), gain)
            choices.append((priority, data))
    if not choices:
        raise RuntimeError("No completed example with a strict beam improvement was found.")
    result = max(choices, key=lambda item: item[0])[1]
    save_json("d3_example.json", result)
    print(f"\nStudent ID: {STUDENT_ID}\nD3 | Base step 300 | Beam k=3, alpha=0")
    for key in ["split", "index", "source", "target", "greedy", "beam_k3", "first_difference"]:
        print(f"{key}: {result[key]}")
    print("Step   Greedy       log p        Beam        log p")
    gt, bt = result["greedy_logp"], result["beam_logp"]
    def entry(rows, i):
        if i >= len(rows):
            return " " * 20
        ch, value = rows[i]
        return f"{ch!r:<8}{value:12.7f}"
    for i in range(max(len(gt), len(bt))):
        print(f"{i+1:>3}    {entry(gt, i)}    {entry(bt, i)}")
    print("Include <eos> when adding the log probabilities. Exclude the prompt.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["d1", "d2", "d3", "all"], nargs="?", default="all")
    part = parser.parse_args().part
    print(f"Student ID: {STUDENT_ID}", flush=True)
    assert len(DATA) == 400
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    if part in ("d1", "d2", "all"):
        base = load_model(step=3000)
        if part in ("d1", "all"):
            d1(base)
        if part in ("d2", "all"):
            d2(base)
    if part in ("d3", "all"):
        d3(load_model(step=300))
    print(f"\nResults saved in {OUT}")
