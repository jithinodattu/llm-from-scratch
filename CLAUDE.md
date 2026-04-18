# CLAUDE.md — Nano-LLM From Scratch (NumPy-only)

> Project context file for AI-assisted development. Read this before writing any code.

---

## 1. Project Goal

Build a **minimal decoder-only Transformer language model** entirely in NumPy, trainable on a single CPU in under an hour. This is an **educational reference implementation** — clarity and correctness beat performance. Every gradient is hand-derived; nothing is hidden behind a framework.

When done, you should be able to:
1. Train on the Tiny Shakespeare corpus.
2. Generate plausible Shakespeare-like text character-by-character.
3. Read every line of code and understand exactly what each tensor represents.

---

## 2. Hard Constraints

| Constraint | Rule |
|---|---|
| Libraries | **Only `numpy`** for numerical work. `tqdm` and `pickle` allowed for ergonomics. **No** PyTorch, JAX, TF, autograd, scipy. |
| Hardware | CPU only. No multiprocessing in v1. |
| Precision | `np.float32` throughout. Avoid `float64` (memory) and `float16` (instability without careful scaling). |
| Backprop | **Hand-implemented.** Every layer exposes `forward()` and `backward()`. No autodiff. |
| Reproducibility | Seed NumPy at the top of every entry-point script. |

---

## 3. Target Architecture & Scale

A "nano" decoder-only Transformer — same skeleton as GPT/Llama, just tiny.

```
Config (default):
  vocab_size   = 65       # Tiny Shakespeare character set
  context_len  = 128      # max sequence length
  d_model      = 128      # embedding/residual dim
  n_layers     = 4        # transformer blocks
  n_heads      = 4        # attention heads (head_dim = 32)
  d_ff         = 512      # MLP hidden dim (4 * d_model)
  dropout      = 0.0      # skip dropout in v1 for simplicity
  ~ 250K params total
```

### Architectural choices (deliberately simple)

- **Tokenizer:** character-level. No BPE in v1.
- **Positional encoding:** **learned absolute** positional embeddings (added to token embeddings). RoPE is a v2 enhancement.
- **Normalization:** **LayerNorm**, applied **pre-norm** (before attention/MLP, like GPT-2 and modern LLMs).
- **Attention:** standard multi-head self-attention with **causal mask**. No GQA, no flash attention, no KV cache in training (KV cache is added only for `generate.py`).
- **MLP:** classic 2-layer with **GELU** activation. No SwiGLU.
- **Output head:** linear projection to vocab. **Tie weights** with input embedding (saves params, common practice).
- **Loss:** mean cross-entropy over all positions, computed via log-softmax for numerical stability.
- **Optimizer:** **AdamW** (decoupled weight decay).

---

## 4. Project Structure

```
nano-llm/
├── CLAUDE.md                 # this file
├── README.md                 # user-facing quickstart
├── requirements.txt          # numpy, tqdm
├── data/
│   ├── input.txt             # Tiny Shakespeare (~1MB)
│   └── prepare.py            # download + tokenize → train.npy, val.npy
├── nano_llm/
│   ├── __init__.py
│   ├── config.py             # ModelConfig dataclass
│   ├── tokenizer.py          # CharTokenizer: encode/decode
│   ├── layers.py             # Embedding, LayerNorm, Linear, GELU, MultiHeadAttention, MLP, TransformerBlock
│   ├── model.py              # NanoLLM: assembles the stack, full forward/backward
│   ├── loss.py               # cross_entropy_loss + gradient
│   ├── optimizer.py          # AdamW
│   ├── data_loader.py        # get_batch(split) → (X, Y)
│   ├── train.py              # main training loop
│   └── generate.py           # sampling with KV cache
├── tests/
│   ├── test_gradcheck.py     # numerical gradient checking — CRITICAL
│   ├── test_shapes.py        # forward-pass shape assertions
│   └── test_overfit.py       # model can overfit a tiny batch (sanity check)
└── checkpoints/              # saved weights (.npz)
```

---

## 5. Coding Conventions

### Shape convention (use these letters everywhere)
- `B` = batch size
- `T` = sequence length (tokens in context)
- `D` = `d_model`
- `H` = `n_heads`
- `Dh` = head dim = `D // H`
- `V` = vocab size
- `F` = FFN hidden dim

**Every function docstring must annotate input/output shapes**, e.g.:

```python
def forward(self, x):
    """
    x: [B, T, D]
    returns: [B, T, D]
    """
```

### Layer interface contract

Every layer class follows this exact pattern:

```python
class SomeLayer:
    def __init__(self, ...):
        self.params = {}   # dict of np.ndarray, e.g. {"W": ..., "b": ...}
        self.grads = {}    # populated by backward(), same keys as params
        self.cache = {}    # tensors saved during forward() for backward()

    def forward(self, x, ...):
        # store anything needed for backward in self.cache
        return out

    def backward(self, dout):
        # compute gradients w.r.t. params (store in self.grads)
        # return gradient w.r.t. input
        return dx

    def parameters(self):
        return self.params

    def gradients(self):
        return self.grads
```

The model aggregates parameters from all layers into a flat dict like `{"block_0.attn.W_q": ndarray, ...}` so the optimizer can iterate uniformly.

### Other conventions
- Type hints on every public function.
- No global state. Pass `config` explicitly.
- Initialize weights with **Xavier/Glorot** for linear layers, `N(0, 0.02)` for embeddings (GPT-2 convention).
- All RNG goes through a single `np.random.default_rng(seed)` instance, not the global `np.random`.

---

## 6. Implementation Roadmap

Build in this order. **Do not skip ahead** — each step depends on the previous being correct.

### Phase 1 — Foundations
1. `config.py` — `ModelConfig` dataclass with all hyperparameters.
2. `tokenizer.py` — character-level encode/decode. Test roundtrip.
3. `data/prepare.py` — read `input.txt`, encode, split 90/10, save `train.npy` / `val.npy`.
4. `data_loader.py` — `get_batch(split, batch_size, context_len)` returns `(X, Y)` with shapes `[B, T]`, where `Y` is `X` shifted by 1.

### Phase 2 — Layers (with gradient checks at every step)
5. `Linear` — forward + backward. **Gradcheck before moving on.**
6. `Embedding` — lookup forward, scatter-add backward.
7. `LayerNorm` — careful with the backward pass (it's the trickiest of the simple layers; see §8).
8. `GELU` — forward + backward.
9. `softmax` and `cross_entropy_loss` (combined for stability — see §8).
10. `MultiHeadAttention` — causal mask, scaled dot-product, multi-head reshape. Gradcheck thoroughly.
11. `MLP` — Linear → GELU → Linear.
12. `TransformerBlock` — pre-norm structure with two residual connections.

### Phase 3 — Model & Training
13. `NanoLLM` in `model.py` — embed + positional + N blocks + final LayerNorm + tied LM head.
14. `AdamW` optimizer with bias correction and decoupled weight decay.
15. **Overfit test:** train on a single batch of ~32 tokens; loss should drop to near zero. If it doesn't, debug *here* — not after a 30-minute training run.
16. `train.py` — full training loop with periodic validation loss + checkpointing.

### Phase 4 — Generation
17. `generate.py` — autoregressive sampling with temperature, top-k. Implement KV cache for efficient generation (only here, not in training).

---

## 7. Architectural Reference (forward pass equations)

For one Transformer block at layer ℓ, with input `x ∈ [B, T, D]`:

```
# Pre-norm attention
x_norm = LayerNorm(x)
Q, K, V = x_norm @ W_q, x_norm @ W_k, x_norm @ W_v        # each [B, T, D]
# Reshape to [B, H, T, Dh], apply attention with causal mask
attn = softmax( (Q @ K.T) / sqrt(Dh) + causal_mask ) @ V  # [B, H, T, Dh]
attn = reshape to [B, T, D] @ W_o
x = x + attn                                               # residual #1

# Pre-norm MLP
x_norm = LayerNorm(x)
mlp = GELU(x_norm @ W_1 + b_1) @ W_2 + b_2                # [B, T, D]
x = x + mlp                                                # residual #2
```

Final stage:
```
x = LayerNorm(x)
logits = x @ W_embed.T                                     # [B, T, V] (tied weights)
loss = mean(cross_entropy(logits, targets))
```

---

## 8. Critical Gotchas (read carefully)

These are the things that *will* break if you're not careful.

### Numerical stability
- **Softmax:** always subtract the max before exp: `exp(x - x.max(axis=-1, keepdims=True))`.
- **Combine softmax + cross-entropy** in one function. Computing them separately and chaining gradients works but is unstable. The combined gradient is beautifully simple: `(softmax(logits) - one_hot(targets)) / N`.
- **LayerNorm:** add `eps=1e-5` inside the sqrt.

### LayerNorm backward
The backward pass for LayerNorm is the trickiest standard layer. Derive it carefully on paper before coding. The shortcut formula:
```
dx = (1/σ) * (dy_hat - mean(dy_hat) - x_hat * mean(dy_hat * x_hat))
```
where `dy_hat = dout * gamma`, `x_hat` is the normalized input, and means are over the feature dim.

### Causal mask
- Build once: `mask = np.triu(np.ones((T, T)), k=1) * -1e9`.
- Add to attention logits *before* softmax. Don't multiply.
- Make sure it broadcasts correctly across batch and heads.

### Weight tying
- The same matrix `W_embed` of shape `[V, D]` is used for input embedding (lookup) and output projection (`x @ W_embed.T`).
- During backward, **accumulate gradients from both uses** into the same `dW_embed`. Don't overwrite.

### Adam state
- Store `m` and `v` per parameter, same shape as the parameter.
- Bias correction matters early in training; don't skip it.
- Apply weight decay to the parameter directly (decoupled), **not** to the gradient.

### Data loader
- `Y = X` shifted left by one. So if `X[b, t]` is the input at position `t`, the target is the next character.
- Use `np.random.default_rng(seed).integers(0, len(data) - context_len - 1)` to pick batch starting indices.

---

## 9. Testing Strategy

### Gradient checking (`tests/test_gradcheck.py`) — non-negotiable
For every layer, verify analytical gradients against numerical gradients:
```
grad_numerical ≈ (loss(param + ε) - loss(param - ε)) / (2ε)   with ε = 1e-5
relative_error = |grad_analytical - grad_numerical| / max(|...|, 1e-8)
```
Pass criterion: `relative_error < 1e-4` for every parameter.

Test each layer in isolation with tiny random inputs (`B=2, T=4, D=8`).

### Shape tests (`tests/test_shapes.py`)
Construct the full model with default config, run a forward pass on a `[2, 16]` batch, assert logits shape is `[2, 16, V]`.

### Overfit test (`tests/test_overfit.py`)
Train on a single batch for 200 steps. Loss should drop below 0.1. If it can't memorize a single batch, training will never work.

---

## 10. Training Defaults

```
batch_size    = 32
context_len   = 128
learning_rate = 3e-4
weight_decay  = 0.1
beta1, beta2  = 0.9, 0.95
grad_clip     = 1.0       # global L2 norm clipping
warmup_iters  = 100
total_iters   = 5000
eval_interval = 250       # compute val loss every N iters
eval_iters    = 50        # average val loss over N batches
```

Expected outcome: train loss drops from ~4.2 (random over 65 classes = `ln(65)`) to ~1.5 within 5000 iters. Generations become recognizably Shakespearean ("ROMEO:" structure, plausible word shapes) though semantically nonsensical.

---

## 11. Out of Scope for v1 (deliberate omissions)

These are **not** to be added until the v1 model trains end-to-end. Each is a great v2 exercise:

- BPE tokenizer
- RoPE positional embeddings
- RMSNorm + SwiGLU (Llama-style)
- Grouped-Query Attention
- Mixed-precision training
- Gradient accumulation
- Distributed / multi-process
- Mixture of Experts
- Flash attention
- Dropout (omitted to reduce complexity; the model is small enough that overfitting is mild)

If asked to add any of these mid-v1, **decline and finish v1 first**.

---

## 12. References (for derivation help)

- Andrej Karpathy — *nanoGPT* repo (PyTorch reference for the same architecture).
- Andrej Karpathy — *Let's build GPT from scratch* video.
- Vaswani et al. 2017 — *Attention Is All You Need* (the original).
- "The Annotated Transformer" — Harvard NLP.
- Phil Wang's blog posts on hand-deriving attention gradients.

---

## 13. Definition of Done (v1)

- [ ] All gradient checks pass with relative error < 1e-4.
- [ ] Overfit test reaches loss < 0.1 on a single batch.
- [ ] Full training run completes 5000 iters without NaN.
- [ ] Validation loss drops below 1.7.
- [ ] `generate.py` produces 500 characters of Shakespeare-like output from the prompt `"ROMEO:"`.
- [ ] Every layer file is under 150 lines and self-contained.
- [ ] `README.md` documents how to prepare data, train, and generate.