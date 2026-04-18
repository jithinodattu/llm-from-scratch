"""AdamW optimizer with decoupled weight decay and gradient clipping."""
import numpy as np


# params that should NOT have weight decay applied
_NO_DECAY = {"gamma", "beta", "b"}  # layernorm scale/bias, linear biases


def _no_decay(name: str) -> bool:
    return any(name.endswith(f".{nd}") or name == nd for nd in _NO_DECAY)


class AdamW:
    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 3e-4,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ):
        self.params = params
        self.lr = lr
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.wd = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: dict[str, np.ndarray], lr_override: float | None = None):
        lr = lr_override if lr_override is not None else self.lr
        self.t += 1
        b1, b2, eps = self.beta1, self.beta2, self.eps
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t

        for k, p in self.params.items():
            if k not in grads:
                continue
            g = grads[k].astype(np.float32)
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            update = m_hat / (np.sqrt(v_hat) + eps)
            if not _no_decay(k):
                update = update + self.wd * p   # decoupled weight decay
            p -= lr * update


def clip_grad_norm(grads: dict[str, np.ndarray], max_norm: float) -> float:
    """Clip gradients in-place; return the pre-clip global norm."""
    total_sq = sum((g ** 2).sum() for g in grads.values())
    norm = float(np.sqrt(total_sq))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-6)
        for g in grads.values():
            g *= scale
    return norm
