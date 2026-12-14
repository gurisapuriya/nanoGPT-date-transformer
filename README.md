# nanoGPT Date Transformer

A character-level decoder-only transformer that learns to
convert natural language dates into ISO 8601 format.

## Example

Input: eleventh of march 2001
Output: 2001-03-11

## Objectives

- Implement a decoder-only transformer from scratch in PyTorch.
- Investigate length generalization.
- Conduct architectural ablation studies.
- Visualize self-attention patterns.
- Compare decoding strategies.

## Sinusoidal Positional Encoding

The transformer uses fixed sinusoidal positional encodings
with an embedding dimension of 64 and a maximum sequence
length of 128.

![Positional Encoding](figures/positions.png)

The heatmap illustrates how positional encoding frequencies
vary across embedding dimensions. Lower dimensions oscillate
rapidly, while higher dimensions change more gradually.

## Technologies

- Python
- PyTorch
- NumPy
- Matplotlib

## Project Status

In progress.

## Data

This project uses a data generator file called
tasks.py, which is excluded from this repository.