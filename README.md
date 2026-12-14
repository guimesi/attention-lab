# Attention Lab

Train a small causal Transformer, inspect Q, K and V, and modify attention before softmax to test what changes.

[Interactive demo](https://guimesi.github.io/lab/attention-lab/index.html?lang=en) · [Português](https://guimesi.github.io/lab/attention-lab/index.html?lang=pt)

## Quick start

Run `node test.mjs` on Node.js 22+ and serve the folder with `python -m http.server 8080 --bind 127.0.0.1`.

All 200 held-out inputs were predicted correctly in this constrained task. The 1,800 exhaustive checks include 1,600 available training combinations.

## Documentation

This is a causal Transformer trained for constrained next-word prediction. The vocabulary consists of 6 names, 6 colors and the verb “wears”. The UI maps Portuguese and English labels onto the same token IDs. It uses neither a pretrained language model nor free-text inference.

Serve the folder over HTTP with `python -m http.server 8080 --bind 127.0.0.1` and open the address in a browser. The portfolio links point back to the portfolio.

Use Node.js 22+ in this directory. No dependencies.

- `node test.mjs` exhaustively tests all 1,800 valid name/color/target combinations, causal masks, attention normalization, value aggregation and residual paths.
- `node train.mjs 42 2200 rebuilt.json` reproduces the weights with 24 examples per optimization step, label smoothing and AdamW. A deterministic modular split withholds 200 combinations. Mini-batches are sampled with replacement from the 1,600 training sequences.
- `engine.mjs` implements both inference and reverse-mode differentiation. Each block has two attention heads, 16-dimensional states, a 24-unit ReLU network, pre-normalization, and no dropout. The output reads the last position. A manual cell adjustment adds a bias after temperature scaling, before softmax. Masked cells stay masked.
