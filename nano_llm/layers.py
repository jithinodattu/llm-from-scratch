"""
All hand-implemented layers for NanoLLM.

Layer interface contract:
  params  : dict  {name: ndarray}
  grads   : dict  same keys, populated by backward()
  cache   : dict  tensors saved in forward() for backward()
  forward(x, ...) -> out
  backward(dout)  -> dx
  parameters()    -> self.params
  gradients()     -> self.grads

Shape legend: B=batch, T=seq_len, D=d_model, H=n_heads, Dh=D//H, V=vocab, F=d_ff
"""
import numpy as np


# ---------------------------------------------------------------------------
# Linear
# ---------------------------------------------------------------------------

class Linear:
    """y = x @ W.T + b   [*, D_in] -> [*, D_out]"""

    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator, bias: bool = True):
        scale = np.sqrt(2.0 / (d_in + d_out))  # Xavier/Glorot
        self.params = {
            "W": rng.normal(0, scale, (d_out, d_in)).astype(np.float32),
        }
        if bias:
            self.params["b"] = np.zeros(d_out, dtype=np.float32)
        self.grads: dict = {}
        self.cache: dict = {}
        self._bias = bias

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: [..., D_in] -> [..., D_out]"""
        self.cache["x"] = x
        out = x @ self.params["W"].T
        if self._bias:
            out = out + self.params["b"]
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """dout: [..., D_out] -> dx: [..., D_in]"""
        x = self.cache["x"]
        W = self.params["W"]
        # flatten batch dims
        shape = x.shape
        x_2d = x.reshape(-1, shape[-1])       # [N, D_in]
        dout_2d = dout.reshape(-1, dout.shape[-1])  # [N, D_out]

        self.grads["W"] = dout_2d.T @ x_2d    # [D_out, D_in]
        if self._bias:
            self.grads["b"] = dout_2d.sum(axis=0)
        dx = dout_2d @ W                       # [N, D_in]
        return dx.reshape(shape)

    def parameters(self): return self.params
    def gradients(self): return self.grads


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

class Embedding:
    """Token embedding lookup. W_embed [V, D] is also used as output projection."""

    def __init__(self, vocab_size: int, d_model: int, rng: np.random.Generator):
        self.params = {
            "W": rng.normal(0, 0.02, (vocab_size, d_model)).astype(np.float32),
        }
        self.grads: dict = {}
        self.cache: dict = {}

    def forward(self, idx: np.ndarray) -> np.ndarray:
        """idx: [B, T] int32 -> [B, T, D]"""
        self.cache["idx"] = idx
        return self.params["W"][idx]

    def backward(self, dout: np.ndarray) -> None:
        """dout: [B, T, D]; accumulates into grads['W'] [V, D]."""
        idx = self.cache["idx"]
        V = self.params["W"].shape[0]
        dW = np.zeros_like(self.params["W"])
        np.add.at(dW, idx, dout)
        # accumulate (weight tying calls this twice)
        self.grads["W"] = self.grads.get("W", np.zeros_like(dW)) + dW

    def parameters(self): return self.params
    def gradients(self): return self.grads


# ---------------------------------------------------------------------------
# LayerNorm
# ---------------------------------------------------------------------------

class LayerNorm:
    """Layer normalisation over last axis."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        self.params = {
            "gamma": np.ones(d_model, dtype=np.float32),
            "beta":  np.zeros(d_model, dtype=np.float32),
        }
        self.grads: dict = {}
        self.cache: dict = {}
        self.eps = eps

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: [..., D] -> [..., D]"""
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        x_hat = (x - mu) / np.sqrt(var + self.eps)
        out = self.params["gamma"] * x_hat + self.params["beta"]
        self.cache.update({"x_hat": x_hat, "var": var})
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """dout: [..., D] -> dx: [..., D]"""
        x_hat = self.cache["x_hat"]
        var   = self.cache["var"]
        gamma = self.params["gamma"]
        D = dout.shape[-1]

        self.grads["gamma"] = (dout * x_hat).reshape(-1, D).sum(axis=0)
        self.grads["beta"]  = dout.reshape(-1, D).sum(axis=0)

        dy_hat = dout * gamma                              # [..., D]
        # dx = (1/σ)(dy_hat - mean(dy_hat) - x_hat * mean(dy_hat * x_hat))
        dx = (1.0 / np.sqrt(var + self.eps)) * (
            dy_hat
            - dy_hat.mean(axis=-1, keepdims=True)
            - x_hat * (dy_hat * x_hat).mean(axis=-1, keepdims=True)
        )
        return dx

    def parameters(self): return self.params
    def gradients(self): return self.grads


# ---------------------------------------------------------------------------
# GELU
# ---------------------------------------------------------------------------

class GELU:
    """Gaussian Error Linear Unit (approximate tanh version)."""

    def __init__(self):
        self.params: dict = {}
        self.grads:  dict = {}
        self.cache:  dict = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: [...] -> [...]"""
        c = np.sqrt(2.0 / np.pi)
        inner = c * (x + 0.044715 * x ** 3)
        tanh_val = np.tanh(inner)
        out = 0.5 * x * (1.0 + tanh_val)
        self.cache.update({"x": x, "tanh_val": tanh_val, "inner": inner})
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x = self.cache["x"]
        tanh_val = self.cache["tanh_val"]
        inner = self.cache["inner"]
        c = np.sqrt(2.0 / np.pi)
        # d/dx [0.5 x (1 + tanh(inner))]
        dtanh = 1.0 - tanh_val ** 2          # sech²
        dinner_dx = c * (1.0 + 3 * 0.044715 * x ** 2)
        dgelu = 0.5 * (1.0 + tanh_val) + 0.5 * x * dtanh * dinner_dx
        return dout * dgelu

    def parameters(self): return self.params
    def gradients(self): return self.grads


# ---------------------------------------------------------------------------
# Cross-entropy loss (fused softmax + CE)
# ---------------------------------------------------------------------------

def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray):
    """
    logits : [B, T, V]  float32
    targets: [B, T]     int32
    Returns (loss scalar, dlogits [B, T, V])
    """
    B, T, V = logits.shape
    # numerically stable softmax
    lmax = logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits - lmax)
    probs = ex / ex.sum(axis=-1, keepdims=True)  # [B, T, V]

    # gather correct-class log-probs
    flat_probs = probs.reshape(-1, V)            # [N, V]
    flat_targets = targets.reshape(-1)           # [N]
    correct = flat_probs[np.arange(len(flat_targets)), flat_targets]
    loss = -np.log(correct + 1e-8).mean()

    # gradient: (probs - one_hot) / N
    N = B * T
    dlogits = flat_probs.copy()
    dlogits[np.arange(N), flat_targets] -= 1.0
    dlogits /= N
    return loss, dlogits.reshape(B, T, V)


# ---------------------------------------------------------------------------
# MultiHeadAttention
# ---------------------------------------------------------------------------

class MultiHeadAttention:
    """Causal multi-head self-attention."""

    def __init__(self, d_model: int, n_heads: int, rng: np.random.Generator):
        assert d_model % n_heads == 0
        self.D, self.H, self.Dh = d_model, n_heads, d_model // n_heads
        self.W_q = Linear(d_model, d_model, rng, bias=False)
        self.W_k = Linear(d_model, d_model, rng, bias=False)
        self.W_v = Linear(d_model, d_model, rng, bias=False)
        self.W_o = Linear(d_model, d_model, rng, bias=False)
        self.params: dict = {}   # filled by NanoLLM via flat param dict
        self.grads:  dict = {}
        self.cache:  dict = {}

    # expose sub-layer params/grads for NanoLLM to collect
    def _sub_layers(self):
        return {"W_q": self.W_q, "W_k": self.W_k, "W_v": self.W_v, "W_o": self.W_o}

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: [B, T, D] -> [B, T, D]"""
        B, T, D = x.shape
        H, Dh = self.H, self.Dh

        Q = self.W_q.forward(x)   # [B, T, D]
        K = self.W_k.forward(x)
        V = self.W_v.forward(x)

        # split heads: [B, T, D] -> [B, H, T, Dh]
        def split(t):
            return t.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)

        Q, K, V = split(Q), split(K), split(V)

        # scaled dot-product
        scale = 1.0 / np.sqrt(Dh)
        scores = Q @ K.transpose(0, 1, 3, 2) * scale  # [B, H, T, T]

        # causal mask
        mask = np.triu(np.ones((T, T), dtype=np.float32), k=1) * -1e9
        scores = scores + mask

        # softmax (stable)
        scores -= scores.max(axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn /= attn.sum(axis=-1, keepdims=True)        # [B, H, T, T]

        out = attn @ V                                   # [B, H, T, Dh]

        # merge heads: [B, H, T, Dh] -> [B, T, D]
        out = out.transpose(0, 2, 1, 3).reshape(B, T, D)
        out = self.W_o.forward(out)

        self.cache.update({"Q": Q, "K": K, "V": V, "attn": attn, "B": B, "T": T})
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """dout: [B, T, D] -> dx: [B, T, D]"""
        Q, K, V = self.cache["Q"], self.cache["K"], self.cache["V"]
        attn = self.cache["attn"]
        B, T = self.cache["B"], self.cache["T"]
        H, Dh, D = self.H, self.Dh, self.D
        scale = 1.0 / np.sqrt(Dh)

        # --- W_o backward ---
        dout_o = self.W_o.backward(dout)  # [B, T, D]

        # merge heads -> split heads
        d_out_heads = dout_o.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)  # [B, H, T, Dh]

        # d_attn_V: attn @ V = out_heads  =>  d_attn = d_out_heads @ V.T
        dV   = attn.transpose(0, 1, 3, 2) @ d_out_heads  # [B, H, T, Dh]
        d_attn = d_out_heads @ V.transpose(0, 1, 3, 2)   # [B, H, T, T]

        # softmax backward: ds = attn * (d_attn - sum(d_attn*attn, -1, keepdims))
        d_scores = attn * (d_attn - (d_attn * attn).sum(axis=-1, keepdims=True))
        d_scores = d_scores * scale                       # [B, H, T, T]

        dQ = d_scores @ K                                 # [B, H, T, Dh]
        dK = d_scores.transpose(0, 1, 3, 2) @ Q          # [B, H, T, Dh]

        # merge heads back to [B, T, D]
        def merge(t):
            return t.transpose(0, 2, 1, 3).reshape(B, T, D)

        dQ = merge(dQ)
        dK = merge(dK)
        dV = merge(dV)

        dx_q = self.W_q.backward(dQ)
        dx_k = self.W_k.backward(dK)
        dx_v = self.W_v.backward(dV)
        return dx_q + dx_k + dx_v

    def parameters(self): return self.params  # unused directly; NanoLLM uses _sub_layers
    def gradients(self): return self.grads


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

class MLP:
    """Two-layer feed-forward: Linear -> GELU -> Linear."""

    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator):
        self.fc1 = Linear(d_model, d_ff, rng)
        self.act = GELU()
        self.fc2 = Linear(d_ff, d_model, rng)
        self.params: dict = {}
        self.grads:  dict = {}
        self.cache:  dict = {}

    def _sub_layers(self):
        return {"fc1": self.fc1, "fc2": self.fc2}

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: [B, T, D] -> [B, T, D]"""
        h = self.fc1.forward(x)
        h = self.act.forward(h)
        return self.fc2.forward(h)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        dh = self.fc2.backward(dout)
        dh = self.act.backward(dh)
        return self.fc1.backward(dh)

    def parameters(self): return self.params
    def gradients(self): return self.grads


# ---------------------------------------------------------------------------
# TransformerBlock
# ---------------------------------------------------------------------------

class TransformerBlock:
    """Pre-norm decoder block: LN -> Attn -> residual, LN -> MLP -> residual."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, rng: np.random.Generator):
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, rng)
        self.ln2 = LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, rng)
        self.params: dict = {}
        self.grads:  dict = {}
        self.cache:  dict = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: [B, T, D] -> [B, T, D]"""
        # attention sub-layer
        x_norm = self.ln1.forward(x)
        attn_out = self.attn.forward(x_norm)
        x = x + attn_out
        # MLP sub-layer
        x_norm2 = self.ln2.forward(x)
        mlp_out = self.mlp.forward(x_norm2)
        x = x + mlp_out
        self.cache["x_after_attn"] = x  # needed? no — grads flow via closures
        return x

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """dout: [B, T, D] -> dx: [B, T, D]"""
        # MLP residual: dx = dout + d(mlp branch)
        dmlp_out = self.mlp.backward(self.ln2.backward(dout))
        dx = dout + dmlp_out

        # Attn residual
        dattn_out = self.attn.backward(self.ln1.backward(dx))
        dx = dx + dattn_out
        return dx

    def parameters(self): return self.params
    def gradients(self): return self.grads
