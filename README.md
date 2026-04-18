# Nano-LLM From Scratch

A minimal decoder-only Transformer language model built entirely in NumPy — no PyTorch, no JAX, no autograd. Every gradient is hand-derived. Every tensor has a name.

Train on Tiny Shakespeare in under an hour on a laptop CPU and watch the loss drop from `ln(65) ≈ 4.17` to `~1.5`.

---

## Why this exists

Most LLM tutorials hand-wave the math and let a framework do the real work. This repo is different: every layer exposes a `forward()` and `backward()`, the gradients are derived on paper and coded by hand, and gradient checks verify they are correct. If you read this code top-to-bottom, you will understand exactly what every tensor represents and why.

---

## Architecture

A "nano" decoder-only Transformer — the same skeleton as GPT-2, just tiny enough to train on a CPU.

```
vocab_size   = 65       # character-level (Tiny Shakespeare)
context_len  = 128
d_model      = 128
n_layers     = 4
n_heads      = 4        # head_dim = 32
d_ff         = 512      # 4 × d_model
~250K parameters total
```

| Component | Choice | Why |
|---|---|---|
| Tokenizer | Character-level | Simplest possible; zero dependencies |
| Positional encoding | Learned absolute | Same as GPT-2; easy to understand |
| Normalization | Pre-LayerNorm | Modern default; more stable training |
| Attention | Causal multi-head self-attention | Standard decoder attention |
| MLP | Linear → GELU → Linear | Classic FFN |
| Output head | Tied to input embedding | Saves params; common practice |
| Optimizer | AdamW | Decoupled weight decay |

---

## Project structure

```
nano-llm/
├── data/
│   ├── prepare.py          # download + tokenize → train.npy, val.npy
│   └── input.txt           # Tiny Shakespeare (~1 MB)
├── nano_llm/
│   ├── config.py           # ModelConfig and TrainConfig dataclasses
│   ├── tokenizer.py        # CharTokenizer: encode / decode
│   ├── layers.py           # Linear, Embedding, LayerNorm, GELU,
│   │                       #   MultiHeadAttention, MLP, TransformerBlock
│   ├── model.py            # NanoLLM: assembles the stack, forward + backward
│   ├── loss.py             # cross_entropy_loss + gradient (fused for stability)
│   ├── optimizer.py        # AdamW with bias correction + grad clipping
│   ├── data_loader.py      # DataLoader: random batch sampling
│   ├── train.py            # training loop with eval + checkpointing
│   └── generate.py         # autoregressive sampling with KV cache
├── tests/
│   ├── test_gradcheck.py   # numerical gradient verification (non-negotiable)
│   ├── test_shapes.py      # forward-pass shape assertions
│   └── test_overfit.py     # model can memorize a single batch
└── checkpoints/            # saved weights (.pkl)
```

---

## Quick start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy tqdm
```

### 2. Prepare data

```bash
python data/prepare.py
```

Downloads Tiny Shakespeare (~1 MB), builds the character-level vocab, and saves `data/train.npy`, `data/val.npy`, and `data/tokenizer.pkl`.

### 3. Train

```bash
python nano_llm/train.py
```

Trains for 5 000 iterations with cosine learning-rate decay. A checkpoint is saved to `checkpoints/best.pkl` whenever the validation loss improves.

Expected output:

```
Parameters: 252,993
step   250 | train 2.5831 | val 2.6044 | lr 3.00e-04 | gnorm 0.821
step   500 | train 2.1973 | val 2.2350 | lr 2.99e-04 | gnorm 0.654
...
step  5000 | train 1.4912 | val 1.6203 | lr 3.00e-05 | gnorm 0.312
Done. Best val loss: 1.6203
```

Training takes roughly 30–50 minutes on a modern CPU.

### 4. Generate text

```bash
python nano_llm/generate.py --prompt "ROMEO:" --tokens 500
```

Options:

| Flag | Default | Description |
|---|---|---|
| `--checkpoint` | `checkpoints/best.pkl` | Path to saved weights |
| `--prompt` | `\n` | Seed text |
| `--tokens` | `300` | Number of tokens to generate |
| `--temperature` | `0.8` | Sampling temperature (higher = more random) |
| `--top_k` | `40` | Top-k filtering (0 = disabled) |
| `--seed` | `0` | RNG seed for reproducibility |

---

## Running tests

```bash
pytest tests/
```

### What the tests check

**`test_gradcheck.py`** — the most important test. For every layer, computes gradients analytically (via `backward()`) and numerically (finite differences with ε = 1e-5) and asserts the relative error is below 1e-4. If this fails, the backward pass is wrong.

**`test_shapes.py`** — constructs the full model and verifies that every intermediate tensor has the expected shape.

**`test_overfit.py`** — trains on a single batch for 200 steps and checks that loss drops below 0.1. If the model can't memorize 32 sequences, something is broken in the forward or backward pass.

---

## Layer interface

Every layer follows the same contract:

```python
class SomeLayer:
    params: dict   # {"W": ndarray, "b": ndarray, ...}
    grads:  dict   # same keys, populated by backward()
    cache:  dict   # tensors saved in forward() for use in backward()

    def forward(self, x): ...   # returns output
    def backward(self, dout): ...  # returns dx, populates self.grads
    def parameters(self): return self.params
    def gradients(self): return self.grads
```

`NanoLLM` aggregates all parameters into a flat dict like `{"block_0.attn.W_q": ndarray, ...}` so the optimizer can iterate uniformly.

---

## Key implementation notes

### Numerical stability
- Softmax always subtracts the row maximum before `exp`.
- Softmax and cross-entropy are fused: the combined gradient simplifies to `(probs - one_hot(targets)) / N`.
- LayerNorm adds `eps = 1e-5` inside the sqrt.

### LayerNorm backward
The trickiest standard layer. The shortcut formula used here:

```
dx = (1/σ) * (dy_hat − mean(dy_hat) − x_hat * mean(dy_hat * x_hat))
```

where `dy_hat = dout * gamma` and means are taken over the feature dimension.

### Causal mask
Built as `np.triu(np.ones((T, T)), k=1) * -1e9` and **added** (not multiplied) to attention logits before softmax. The mask is constructed fresh each forward pass to handle variable sequence lengths.

### Weight tying
`W_embed [V, D]` serves as both the input embedding lookup and the output projection (`x @ W_embed.T`). During backward, gradients from both uses are **accumulated** into the same `dW_embed`.

### KV cache (generation only)
`generate.py` maintains per-layer key/value caches so each new token only requires a single forward step through the network rather than re-processing the full context. The training loop does not use a KV cache.

---

## Training hyperparameters

```python
batch_size   = 32
context_len  = 128
lr           = 3e-4     # peak; cosine decay to 3e-5
weight_decay = 0.1
beta1, beta2 = 0.9, 0.95
grad_clip    = 1.0      # global L2 norm clipping
warmup_iters = 100
total_iters  = 5000
```

---

## What you will learn by reading this code

- How the forward pass of a decoder Transformer works, tensor by tensor.
- How to derive and implement backpropagation for attention, LayerNorm, and GELU by hand.
- Why softmax and cross-entropy are combined for numerical stability.
- How AdamW differs from Adam (decoupled weight decay, bias correction).
- How KV caching speeds up autoregressive generation.
- How gradient checking works and why it matters.

---

## Hard constraints (by design)

| Constraint | Rule |
|---|---|
| Libraries | Only `numpy`. `tqdm` and `pickle` for ergonomics. No PyTorch, JAX, scipy. |
| Hardware | CPU only. No multiprocessing. |
| Precision | `float32` throughout. |
| Backprop | Hand-implemented. No autodiff. |

---

## References

- Andrej Karpathy — [nanoGPT](https://github.com/karpathy/nanoGPT) (PyTorch reference for the same architecture)
- Andrej Karpathy — *Let's build GPT from scratch* (YouTube)
- Vaswani et al. 2017 — *Attention Is All You Need*
- Harvard NLP — *The Annotated Transformer*
