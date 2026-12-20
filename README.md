# nanoGPT Date Transformer

How well can a character-level Transformer convert written dates into `YYYY-MM-DD` when the input is longer than anything it saw during training?

I implemented a decoder-only Transformer in PyTorch and compared nine architectures and eleven decoding strategies. The base model converted **1,000 of 1,000** held-out dates at familiar lengths, but only **292 of 1,000** longer dates. With the same parameter count and no explicit positional encodings, the model got **887 of 1,000** longer dates right.

| Input | Expected date | Base model | No explicit positions |
|---|---|---|---|
| sixth of june 2033 | `2033-06-06` | `2033-06-06` | `2033-06-06` |
| twenty eighth of december 1971 | `1971-12-28` | `17-18-20` | `1971-12-28` |

[Results](#architecture-results) · [Attention maps](#attention-maps) · [Decoding](#decoding-strategies) · [Run locally](#run-locally) · [Source files](#source-files)

## Architecture results

Each model trained for 3,000 steps with seed 0. Evaluation uses greedy decoding and **exact match**. One wrong character makes the entire date incorrect. Each test column covers 1,000 examples. Loss is the cross-entropy on the final training batch. The last column shows CPU training time.

| Configuration | Parameters | Final loss | `test_in` | `test_long` | Minutes |
|---|---:|---:|---:|---:|---:|
| [Base · sinusoidal](results/base/) | 204,967 | 0.000241 | 100.00% | 29.20% | 0.79 |
| [No causal mask](results/no_mask/) | 204,967 | 0.000259 | 0.00% | 0.00% | 0.72 |
| [No explicit positions](results/no_pos/) | 204,967 | 0.000244 | 100.00% | **88.70%** | 0.75 |
| [Learned positions](results/learned/) | 213,159 | 0.000268 | 100.00% | 0.00% | 0.76 |
| [Rotary positions (RoPE)](results/rope/) | 204,967 | 0.000270 | 100.00% | 46.80% | 0.91 |
| [No feed-forward layer](results/no_ffn/) | 72,103 | 0.000276 | 100.00% | 25.90% | 0.52 |
| [One attention head](results/one_head/) | 204,967 | 0.000229 | 100.00% | 27.40% | 0.51 |
| [Eight layers](results/deep/) | 404,903 | 0.000217 | 100.00% | 34.40% | 1.39 |
| [Eight layers, no skips or LayerNorm](results/deep_noskip/) | 402,855 | 1.796759 | 0.00% | 0.00% | 1.27 |

![Training loss on a logarithmic scale for all nine configurations over 3,000 steps](figures/ablation_loss.png)

Three comparisons explain why the loss curves alone can be misleading.

- **Causal masking.** Without the mask, the model can see future answer characters during training. Its loss fell to 0.000259, yet it failed every example when it had to generate the answer one character at a time.
- **Position information.** Removing explicit positions gained 59.5 percentage points on longer dates. The causal mask still gives each position a different visible prefix, so the model can infer some order. The experiment leaves open how it used that information.
- **Depth.** The eight-layer model reached the lowest final loss and scored 34.4% on longer dates. The eight-layer variant without residual connections or layer normalization struggled to train. That run changed both components together, so it cannot isolate their individual effects.

### Where accuracy drops

The longest training input contained 26 characters. With just one more character, the base model still got 282 of 317 dates right. With two more, it got only 10 of 222 right. It missed all 461 inputs of length 29 or more.

| Input characters | Examples | Sinusoidal | Learned | RoPE | No explicit positions |
|---:|---:|---:|---:|---:|---:|
| 27 | 317 | 89.0% | 0.0% | 98.7% | 100.0% |
| 28 | 222 | 4.5% | 0.0% | 41.9% | 100.0% |
| 29 | 212 | 0.0% | 0.0% | 10.4% | 79.2% |
| 30 | 176 | 0.0% | 0.0% | 15.9% | 73.3% |
| 31 | 59 | 0.0% | 0.0% | 20.3% | 62.7% |
| 32 | 14 | 0.0% | 0.0% | 0.0% | 100.0% |

These percentages come from grouping the saved [base](results/base/test_long_predictions.csv), [learned](results/learned/test_long_predictions.csv), [RoPE](results/rope/test_long_predictions.csv), and [no-position](results/no_pos/test_long_predictions.csv) predictions by source length. The longest group has only 14 examples, and the spelling of days and months changes with length. A useful follow-up would test the same dates with several equivalent phrasings across multiple seeds.

## Attention maps

Each row represents one generated character. Each column represents a token in the prompt or generated answer. The white dashed line marks the end of the prompt. Colors show mean attention across the four heads in the last layer. Read each map against its own color scale.

### Two correct dates

For `sixth of june 2033`, the first four rows peak at columns 16, 17, 18 and 19. Those columns spell `2033`. The same diagonal appears at columns 21–24 for `sixteenth of march 1984`. In both cases, the model appears to copy the year from left to right.

![Correct predictions for June 6, 2033 and March 16, 1984 with diagonal attention over the year digits](figures/C_correct_attention.png)

### A skipped digit on a longer date

For `twenty eighth of december 1971`, the base model starts with `17`. On the second row, attention peaks at the `7` in column 30 with weight 0.2654. The expected `9` in column 29 receives only 0.0874. That jump matches the first output error.

![Base model attention on December 28, 1971 showing a jump from the first to the third year digit](figures/C_wrong_attention.png)

### The same input with learned positions

The learned-position model generates `19-28-128-20`. Row 2 peaks at column 28 again, even though the model correctly writes `9`. The first wrong character comes one step later, when it writes a hyphen instead of `7`. This example shows why an attention peak alone cannot explain a prediction.

![Learned positional embeddings on the same December date with the first incorrect output at row 3](figures/B3_3_learned_attention.png)

[Saved attention matrices](results/attention/) · [Map generation code](attention_maps.py)

## Decoding strategies

To isolate the effect of decoding, I kept the step-3,000 base checkpoint fixed and used the first **200 examples from each test set**. Greedy gets 73 of these 200 long dates right (36.5%). The full-set result above uses all 1,000 long dates (29.2%).

| Decoder | `test_in` | `test_long` | Correct | Overall |
|---|---:|---:|---:|---:|
| Greedy | 100.00% | 36.50% | 273/400 | 68.25% |
| Beam · k=2 | 100.00% | 37.00% | 274/400 | 68.50% |
| Beam · k=3 | 100.00% | 37.00% | 274/400 | 68.50% |
| Beam · k=5 | 100.00% | 37.00% | 274/400 | 68.50% |
| Beam · k=3, α=0.6 | 100.00% | 37.00% | 274/400 | 68.50% |
| Sampling · T=0.5 | 100.00% | 36.00% | 272/400 | 68.00% |
| Sampling · T=1.0 | 100.00% | 35.50% | 271/400 | 67.75% |
| Sampling · T=1.5 | 90.00% | 21.50% | 223/400 | 55.75% |
| Sampling · T=1.5, top-k=3 | 99.00% | 32.50% | 263/400 | 65.75% |
| Sampling · T=1.5, top-p=0.9 | 100.00% | 36.00% | 272/400 | 68.00% |
| Sampling · T=1.5, min-p=0.1 | 100.00% | 36.00% | 272/400 | 68.00% |

Beam width 1 reproduced greedy on every example. All four wider beam settings gained just one correct date overall. Raising the sampling temperature to 1.5 cost 50 correct predictions relative to greedy. At the same temperature, top-p and min-p each brought the count back from 223 to 272, one short of greedy.

[Decoding results](results/decoding/d1_results.json) · [Predictions for all 400 examples](results/decoding/d1_predictions.csv)

### When beam search helps

At **step 300**, the model was less confident. For `fourteenth of december 2052`, both decoders first produced `2052-1`. Greedy then chose the locally more probable `1`. Beam search retained the alternative `2`, completed the month correctly and produced the right date.

| Decoder | Seventh character | Log probability at step 7 | Output | Total log probability |
|---|---|---:|---|---:|
| Greedy | `1` | -0.91431 | `2052-118` | -3.65384 |
| Beam, k=3 | `2` | -1.13041 | `2052-12-14` | -2.11956 |

The total includes the end token and excludes the prompt. With length penalty α = 0, the higher sum wins. See the [per-character scores](results/decoding/d3_example.json).

### What temperature changes

Across the 400 examples, the model was least confident at the ninth step of `twenty fifth of november 2059`, after generating `205-15-2`. The most likely token had probability 0.22977 across all 39 tokens. To see how temperature changes the distribution, the table below recomputes softmax using only the [five largest logits](results/decoding/d2_logits.json).

| Character | Logit | T = 1 | T = 1.5 |
|---|---:|---:|---:|
| `3` | 4.07787 | 0.25448 | 0.23663 |
| `0` | 3.98310 | 0.23147 | 0.22215 |
| `7` | 3.89614 | 0.21219 | 0.20963 |
| `4` | 3.78428 | 0.18974 | 0.19457 |
| `5` | 3.25822 | 0.11212 | 0.13701 |

At T = 1.5, the first four probabilities sum to about 0.863, so top-p = 0.9 needs the fifth token. The min-p threshold is about 0.02366, below every probability in the table. Both filters keep all five in this example. The decoding benchmark applies each filter to the full vocabulary at every step.

## Data and model

The included [course data generator](tasks.py) creates dates with days 1–28, all twelve months and years 1900–2099. The target always has ten characters. The split uses the combined length of the source and target before special tokens are added. The cutoff is 37 characters.

| Split | Examples | Source characters | Full sequence tokens |
|---|---:|---:|---:|
| Training | 28,163 | 17–26 | 30–39 |
| `test_in` | 1,000 | 17–26 | 30–39 |
| `test_long` | 1,000 | 27–32 | 40–45 |

```text
<bos>sixth of june 2033<sep>2033-06-06<eos>
```

At generation time the model receives the prompt through `<sep>`. During training, the loss scores the ten target characters and `<eos>`. Prompt and padding labels are ignored.

| Component | Base configuration |
|---|---|
| Vocabulary | 35 characters plus `<pad>`, `<bos>`, `<sep>` and `<eos>` |
| Embedding | 64 dimensions, scaled by √64, with fixed sinusoidal positions up to 128 tokens |
| Decoder | 4 post-norm blocks with residual connections and causal self-attention |
| Attention | 4 heads, 16 dimensions per head |
| Feed-forward | 64 → 256 → 64 with ReLU |
| Output | Linear projection to 39 logits per position |
| Optimization | AdamW, batch size 64, gradient clipping at 1.0, seed 0 |
| Decoding | Stop at `<eos>` or after 48 generated tokens |

### Positional encoding

The heatmap shows how the 64 embedding dimensions vary over 128 positions. The curves below it sample three dimensions at different frequencies.

![Sinusoidal positional encoding heatmap and curves for dimensions 0, 16 and 32](figures/positions.png)

### Training dynamics

The base model's batch loss fell from 3.527048 at step 1 to 0.004876 at step 500 and 0.000241 at step 3,000.

![Base model cross-entropy loss dropping rapidly during the first 500 steps](figures/base_loss.png)

The learning rate rose linearly to 0.001 over the first 200 updates, then decayed linearly toward zero.

![Learning rate schedule with a peak at step 200 followed by linear decay](figures/learning_rate.png)

[Training settings](results/base/settings.json) · [Per-step history](results/base/history.csv) · [Base evaluation](results/base/evaluation.json)

## Run locally

The recorded runs used Python 3.13.7 and PyTorch 2.15.0 on CPU. The commands below use a macOS or Linux shell. The repository includes the data generator, figures and results. The model checkpoints are generated locally.

### Inspect saved results

```bash
git clone https://github.com/gurisapuriya/nanoGPT-date-transformer.git
cd nanoGPT-date-transformer
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
printf '%s\n' 'STUDENT_ID = "0"' > student_info.py
python explore_data.py
python experiments.py
```

The code reads the last digit of the local `STUDENT_ID` string to select a task. The placeholder `"0"` selects date conversion. Git ignores `student_info.py`. Running `experiments.py` without flags prints the saved table.

### Reproduce the experiments

The training scripts protect existing results. From the repository root, with the virtual environment active, create a separate run directory and copy the Python files into it. This preserves the published results.

```bash
run_dir="$(mktemp -d "$HOME/nanogpt-run.XXXXXX")"
cp ./*.py "$run_dir/"
cd "$run_dir"
pwd

# Generate the positional encoding and learning rate figures
MPLBACKEND=Agg python plot_positions.py
python train.py

# Train the base model, save checkpoints at steps 300 and 3000, then evaluate
python train.py --train
python evaluate.py

# Train and evaluate the eight variants
python experiments.py --train
python plot_experiments.py

# Compare attention and decoding
python attention_maps.py
python decoding.py
```

New files appear under `results/`, `figures/` and `submission/` inside the printed run directory. To run one decoding analysis at a time, use `python decoding.py d1`, `python decoding.py d2` or `python decoding.py d3`.

## Source files

| Area | Code |
|---|---|
| Data and tokenization | [tasks.py](tasks.py) · [explore_data.py](explore_data.py) · [tokenizer.py](tokenizer.py) · [data.py](data.py) |
| Transformer | [embeddings.py](embeddings.py) · [attention.py](attention.py) · [feedforward.py](feedforward.py) · [block.py](block.py) · [model.py](model.py) |
| Training and evaluation | [train.py](train.py) · [evaluate.py](evaluate.py) · [experiments.py](experiments.py) |
| Visualization | [plot_positions.py](plot_positions.py) · [plot_experiments.py](plot_experiments.py) · [attention_maps.py](attention_maps.py) |
| Decoding | [decoding.py](decoding.py) · [saved results](results/decoding/) |
