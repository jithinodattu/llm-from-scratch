"""NanoLLM: minimal decoder-only Transformer in NumPy."""
import numpy as np
from nano_llm.config import ModelConfig
from nano_llm.layers import Embedding, LayerNorm, TransformerBlock, cross_entropy_loss


class NanoLLM:
    """
    Decoder-only Transformer with weight-tied embeddings.

    params flat dict keys:
        tok_emb.W          [V, D]
        pos_emb.W          [T, D]
        block_{i}.ln1.{gamma,beta}
        block_{i}.attn.{W_q,W_k,W_v,W_o}.W
        block_{i}.ln2.{gamma,beta}
        block_{i}.mlp.fc1.{W,b}
        block_{i}.mlp.fc2.{W,b}
        ln_f.{gamma,beta}
    """

    def __init__(self, cfg: ModelConfig, rng: np.random.Generator):
        self.cfg = cfg
        # --- layers ---
        self.tok_emb = Embedding(cfg.vocab_size, cfg.d_model, rng)
        self.pos_emb = Embedding(cfg.context_len, cfg.d_model, rng)
        self.blocks  = [
            TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, rng)
            for _ in range(cfg.n_layers)
        ]
        self.ln_f = LayerNorm(cfg.d_model)
        # flat param dict (built once)
        self._params: dict[str, np.ndarray] = {}
        self._build_param_dict()

    # ------------------------------------------------------------------
    def _build_param_dict(self):
        p = self._params
        # tok/pos embeddings
        p["tok_emb.W"] = self.tok_emb.params["W"]
        p["pos_emb.W"] = self.pos_emb.params["W"]
        # transformer blocks
        for i, blk in enumerate(self.blocks):
            pf = f"block_{i}"
            # layernorms
            for k, v in blk.ln1.params.items():
                p[f"{pf}.ln1.{k}"] = v
            for k, v in blk.ln2.params.items():
                p[f"{pf}.ln2.{k}"] = v
            # attention sub-layers
            for sub_name, sub_layer in blk.attn._sub_layers().items():
                for k, v in sub_layer.params.items():
                    p[f"{pf}.attn.{sub_name}.{k}"] = v
            # MLP sub-layers
            for sub_name, sub_layer in blk.mlp._sub_layers().items():
                for k, v in sub_layer.params.items():
                    p[f"{pf}.mlp.{sub_name}.{k}"] = v
        # final layernorm
        for k, v in self.ln_f.params.items():
            p[f"ln_f.{k}"] = v

    def parameters(self) -> dict[str, np.ndarray]:
        return self._params

    def num_params(self) -> int:
        return sum(v.size for v in self._params.values())

    # ------------------------------------------------------------------
    def forward(self, idx: np.ndarray, targets: np.ndarray | None = None):
        """
        idx    : [B, T] int32
        targets: [B, T] int32  (optional; required for loss)
        Returns (logits [B, T, V], loss scalar or None)
        """
        B, T = idx.shape
        pos = np.arange(T, dtype=np.int32)[None, :]   # [1, T]

        x = self.tok_emb.forward(idx) + self.pos_emb.forward(pos)  # [B, T, D]

        for blk in self.blocks:
            x = blk.forward(x)

        x = self.ln_f.forward(x)                          # [B, T, D]

        # output projection with tied weights: x @ W_embed.T -> [B, T, V]
        logits = x @ self.tok_emb.params["W"].T            # [B, T, V]

        if targets is None:
            return logits, None

        loss, dlogits = cross_entropy_loss(logits, targets)
        # save for backward
        self._cache = {"x_lnf": x, "dlogits": dlogits, "idx": idx, "pos": pos}
        return logits, loss

    def backward(self):
        """Run full backward pass after forward with targets."""
        dlogits = self._cache["dlogits"]   # [B, T, V]
        x_lnf   = self._cache["x_lnf"]    # [B, T, D]

        # --- output projection backward (weight tying) ---
        # logits = x @ W_embed.T  =>  dW_embed += x.T @ dlogits (transposed)
        #                              dx_lnf   = dlogits @ W_embed
        W_embed = self.tok_emb.params["W"]
        B, T, V = dlogits.shape
        dlogits_2d = dlogits.reshape(-1, V)             # [N, V]
        x_lnf_2d   = x_lnf.reshape(-1, x_lnf.shape[-1])  # [N, D]

        dW_from_proj = x_lnf_2d.T @ dlogits_2d          # [D, V] -> need [V, D]
        dW_from_proj = dW_from_proj.T                    # [V, D]

        dx_lnf = (dlogits_2d @ W_embed).reshape(x_lnf.shape)  # [B, T, D]

        # --- final layernorm backward ---
        dx = self.ln_f.backward(dx_lnf)

        # --- transformer blocks (reverse order) ---
        for blk in reversed(self.blocks):
            dx = blk.backward(dx)

        # --- embeddings backward ---
        # pos_emb: pos was [1,T] broadcast to [B,T,D], so sum over batch first
        self.pos_emb.grads = {}
        self.pos_emb.backward(dx.sum(axis=0, keepdims=True))  # [1, T, D]

        # tok_emb gradient: accumulate both lookup gradient and output-proj gradient
        self.tok_emb.grads = {}  # reset
        self.tok_emb.backward(dx)  # from embedding lookup
        # add weight-tying gradient
        self.tok_emb.grads["W"] = self.tok_emb.grads.get("W", np.zeros_like(W_embed)) + dW_from_proj

    def gradients(self) -> dict[str, np.ndarray]:
        """Collect all gradients into a flat dict with same keys as parameters()."""
        g: dict[str, np.ndarray] = {}
        g["tok_emb.W"] = self.tok_emb.grads.get("W", np.zeros_like(self.tok_emb.params["W"]))
        g["pos_emb.W"] = self.pos_emb.grads.get("W", np.zeros_like(self.pos_emb.params["W"]))

        for i, blk in enumerate(self.blocks):
            pf = f"block_{i}"
            for k in blk.ln1.grads:
                g[f"{pf}.ln1.{k}"] = blk.ln1.grads[k]
            for k in blk.ln2.grads:
                g[f"{pf}.ln2.{k}"] = blk.ln2.grads[k]
            for sub_name, sub_layer in blk.attn._sub_layers().items():
                for k in sub_layer.grads:
                    g[f"{pf}.attn.{sub_name}.{k}"] = sub_layer.grads[k]
            for sub_name, sub_layer in blk.mlp._sub_layers().items():
                for k in sub_layer.grads:
                    g[f"{pf}.mlp.{sub_name}.{k}"] = sub_layer.grads[k]
        for k in self.ln_f.grads:
            g[f"ln_f.{k}"] = self.ln_f.grads[k]
        return g

    def zero_grad(self):
        """Clear all gradient dicts so they don't accumulate across steps."""
        self.tok_emb.grads = {}
        self.pos_emb.grads = {}
        for blk in self.blocks:
            blk.ln1.grads = {}
            blk.ln2.grads = {}
            for sl in blk.attn._sub_layers().values():
                sl.grads = {}
            for sl in blk.mlp._sub_layers().values():
                sl.grads = {}
            blk.mlp.act.grads = {}
        self.ln_f.grads = {}
