"""Shape test: full model forward on [2, 16] batch -> logits [2, 16, V]."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nano_llm.config import ModelConfig
from nano_llm.model import NanoLLM


def test_forward_shapes():
    cfg = ModelConfig(vocab_size=65, context_len=16, d_model=32, n_layers=2, n_heads=4, d_ff=64)
    rng = np.random.default_rng(0)
    model = NanoLLM(cfg, rng)
    idx = rng.integers(0, cfg.vocab_size, size=(2, 16)).astype(np.int32)
    logits, loss = model.forward(idx, targets=idx)
    assert logits.shape == (2, 16, 65), f"bad logits shape: {logits.shape}"
    assert loss is not None and np.isfinite(loss)


def test_param_count():
    cfg = ModelConfig()
    rng = np.random.default_rng(0)
    model = NanoLLM(cfg, rng)
    n = model.num_params()
    print(f"Param count: {n:,}")
    # rough sanity: should be in 200K-400K range for default config
    assert 100_000 < n < 1_000_000
