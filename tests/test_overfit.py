"""Overfit test: 200 steps on one batch -> loss < 0.1."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nano_llm.config import ModelConfig
from nano_llm.model import NanoLLM
from nano_llm.optimizer import AdamW, clip_grad_norm


def test_overfit_single_batch():
    rng = np.random.default_rng(42)
    cfg = ModelConfig(vocab_size=65, context_len=16, d_model=64, n_layers=2, n_heads=4, d_ff=128)
    model = NanoLLM(cfg, rng)
    opt = AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)

    # fixed batch
    idx = rng.integers(0, cfg.vocab_size, size=(4, 16)).astype(np.int32)
    targets = rng.integers(0, cfg.vocab_size, size=(4, 16)).astype(np.int32)

    losses = []
    for step in range(200):
        model.zero_grad()
        _, loss = model.forward(idx, targets)
        model.backward()
        grads = model.gradients()
        clip_grad_norm(grads, 1.0)
        opt.step(grads)
        losses.append(float(loss))

    final_loss = losses[-1]
    print(f"Final loss after 200 steps: {final_loss:.4f}")
    assert final_loss < 0.1, f"Overfit test failed: loss={final_loss:.4f}"
