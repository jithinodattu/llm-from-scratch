"""Text generation with KV cache (inference only)."""
import os
import sys
import pickle
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nano_llm.config import ModelConfig
from nano_llm.model import NanoLLM
from nano_llm.layers import LayerNorm, MultiHeadAttention


# ---------------------------------------------------------------------------
# KV-cache aware forward helpers
# ---------------------------------------------------------------------------

def _mha_forward_cached(
    attn: MultiHeadAttention,
    x: np.ndarray,          # [1, 1, D] — single new token
    k_cache: np.ndarray,    # [1, H, t_past, Dh]
    v_cache: np.ndarray,    # [1, H, t_past, Dh]
):
    """Single-step MHA with growing KV cache. Returns (out [1,1,D], k_cache, v_cache)."""
    B, _, D = x.shape
    H, Dh = attn.H, attn.Dh

    q = attn.W_q.forward(x).reshape(B, 1, H, Dh).transpose(0, 2, 1, 3)  # [1,H,1,Dh]
    k = attn.W_k.forward(x).reshape(B, 1, H, Dh).transpose(0, 2, 1, 3)  # [1,H,1,Dh]
    v = attn.W_v.forward(x).reshape(B, 1, H, Dh).transpose(0, 2, 1, 3)  # [1,H,1,Dh]

    k_cache = np.concatenate([k_cache, k], axis=2)  # [1,H,t+1,Dh]
    v_cache = np.concatenate([v_cache, v], axis=2)

    scale = 1.0 / np.sqrt(Dh)
    scores = (q @ k_cache.transpose(0, 1, 3, 2)) * scale  # [1,H,1,t+1]
    # no causal mask needed: query always attends to all past + present tokens
    scores -= scores.max(axis=-1, keepdims=True)
    attn_w = np.exp(scores)
    attn_w /= attn_w.sum(axis=-1, keepdims=True)

    out = attn_w @ v_cache                                 # [1,H,1,Dh]
    out = out.transpose(0, 2, 1, 3).reshape(B, 1, D)      # [1,1,D]
    out = attn.W_o.forward(out)
    return out, k_cache, v_cache


def _block_forward_cached(blk, x, kv_caches):
    """One transformer block step with KV cache."""
    x_norm = blk.ln1.forward(x)
    attn_out, kv_caches[0], kv_caches[1] = _mha_forward_cached(
        blk.attn, x_norm, kv_caches[0], kv_caches[1]
    )
    x = x + attn_out
    x_norm2 = blk.ln2.forward(x)
    mlp_out = blk.mlp.forward(x_norm2)
    x = x + mlp_out
    return x, kv_caches


def generate(
    model: NanoLLM,
    prompt_ids: list[int],
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """
    Autoregressive generation with KV cache.
    Returns the full sequence (prompt + generated).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    cfg = model.cfg
    H, Dh = cfg.n_heads, cfg.d_model // cfg.n_heads

    # --- prefill: run full forward on the prompt to warm up KV caches ---
    # Build initial KV caches from the prompt
    # We do this by running the prompt through each block step-by-step
    # using the cached variant, starting from empty caches.
    kv_per_block = [
        [np.zeros((1, H, 0, Dh), dtype=np.float32),
         np.zeros((1, H, 0, Dh), dtype=np.float32)]
        for _ in range(cfg.n_layers)
    ]

    ids = list(prompt_ids)

    # prefill all prompt tokens through KV cache (correct way)
    for t, tok_id in enumerate(prompt_ids):
        pos_id = np.array([[t]], dtype=np.int32)
        tok_id_arr = np.array([[tok_id]], dtype=np.int32)
        x = (model.tok_emb.params["W"][tok_id_arr] +
             model.pos_emb.params["W"][pos_id])    # [1,1,D]
        for i, blk in enumerate(model.blocks):
            x, kv_per_block[i] = _block_forward_cached(blk, x, kv_per_block[i])

    # --- autoregressive decoding ---
    for _ in range(max_new_tokens):
        t = len(ids) - 1
        if t >= cfg.context_len:
            break

        tok_id = ids[-1]
        pos_id = np.array([[t]], dtype=np.int32)
        tok_id_arr = np.array([[tok_id]], dtype=np.int32)

        x = (model.tok_emb.params["W"][tok_id_arr] +
             model.pos_emb.params["W"][pos_id])    # [1,1,D]

        for i, blk in enumerate(model.blocks):
            x, kv_per_block[i] = _block_forward_cached(blk, x, kv_per_block[i])

        x = model.ln_f.forward(x)                 # [1,1,D]
        logits = (x @ model.tok_emb.params["W"].T)[0, 0]  # [V]

        # temperature + top-k sampling
        logits = logits / temperature
        if top_k > 0:
            kth = np.partition(logits, -top_k)[-top_k]
            logits = np.where(logits < kth, -1e9, logits)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        next_id = int(rng.choice(len(probs), p=probs))
        ids.append(next_id)

    return ids


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best.pkl")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.checkpoint, "rb") as f:
        ckpt = pickle.load(f)

    with open("data/tokenizer.pkl", "rb") as f:
        tok = pickle.load(f)

    cfg = ModelConfig()
    rng_gen = np.random.default_rng(0)
    model = NanoLLM(cfg, rng_gen)

    # load checkpoint weights
    for k, v in ckpt["params"].items():
        # navigate to the right param array and copy in-place
        model.parameters()[k][:] = v

    prompt_ids = tok.encode(args.prompt)
    rng_sample = np.random.default_rng(args.seed)
    out_ids = generate(
        model, prompt_ids,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        rng=rng_sample,
    )
    print(tok.decode(out_ids))


if __name__ == "__main__":
    main()
