"""Gradient checks for all differentiable layers.

Passes when relative error < 1e-4 for every parameter.
ε = 1e-5, inputs: B=2, T=4, D=8
"""
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nano_llm.layers import Linear, LayerNorm, GELU, MultiHeadAttention, MLP, cross_entropy_loss

RNG = np.random.default_rng(0)
EPS = 1e-5
TOL = 1e-4
B, T, D = 2, 4, 8
DTYPE = np.float64  # float64 required for eps=1e-5 numerical gradients to meet 1e-4 tolerance


def rel_error(a, b):
    return np.abs(a - b) / np.maximum(np.abs(a), np.maximum(np.abs(b), 1e-8))


def numerical_grad(fn, x, eps=EPS):
    """fn: x -> scalar. Returns numerical gradient same shape as x."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        fp = fn(x)
        x[idx] = orig - eps
        fm = fn(x)
        grad[idx] = (fp - fm) / (2 * eps)
        x[idx] = orig
        it.iternext()
    return grad


# ---------------------------------------------------------------------------
# Linear
# ---------------------------------------------------------------------------

class TestLinear:
    def setup_method(self):
        self.layer = Linear(D, D // 2, RNG)
        self.x = RNG.normal(size=(B, T, D)).astype(DTYPE)

    def _loss(self, x):
        return self.layer.forward(x).sum()

    def test_dx(self):
        self.layer.forward(self.x)
        dout = np.ones((B, T, D // 2), dtype=DTYPE)
        dx_an = self.layer.backward(dout)
        dx_num = numerical_grad(lambda x: self.layer.forward(x).sum(), self.x.copy())
        assert rel_error(dx_an, dx_num).max() < TOL

    def test_dW(self):
        self.layer.forward(self.x)
        dout = np.ones((B, T, D // 2), dtype=DTYPE)
        self.layer.backward(dout)
        W = self.layer.params["W"].astype(DTYPE)
        self.layer.params["W"] = W

        def f(w):
            self.layer.params["W"] = w
            return self.layer.forward(self.x).sum()

        dW_num = numerical_grad(f, W.copy())
        self.layer.params["W"] = W
        assert rel_error(self.layer.grads["W"], dW_num).max() < TOL


# ---------------------------------------------------------------------------
# LayerNorm
# ---------------------------------------------------------------------------

class TestLayerNorm:
    def setup_method(self):
        self.layer = LayerNorm(D)
        self.x = RNG.normal(size=(B, T, D)).astype(DTYPE)

    def test_dx(self):
        out = self.layer.forward(self.x)
        dout = RNG.normal(size=out.shape).astype(DTYPE)
        dx_an = self.layer.backward(dout)

        def f(x):
            return (self.layer.forward(x) * dout).sum()

        dx_num = numerical_grad(f, self.x.copy())
        assert rel_error(dx_an, dx_num).max() < TOL

    def test_dgamma(self):
        out = self.layer.forward(self.x)
        dout = RNG.normal(size=out.shape).astype(DTYPE)
        self.layer.backward(dout)
        gamma = self.layer.params["gamma"].astype(DTYPE)
        self.layer.params["gamma"] = gamma

        def f(g):
            self.layer.params["gamma"] = g
            return (self.layer.forward(self.x) * dout).sum()

        dg_num = numerical_grad(f, gamma.copy())
        self.layer.params["gamma"] = gamma
        assert rel_error(self.layer.grads["gamma"], dg_num).max() < TOL


# ---------------------------------------------------------------------------
# GELU
# ---------------------------------------------------------------------------

class TestGELU:
    def setup_method(self):
        self.layer = GELU()
        self.x = RNG.normal(size=(B, T, D)).astype(DTYPE)

    def test_dx(self):
        out = self.layer.forward(self.x)
        dout = RNG.normal(size=out.shape).astype(DTYPE)
        dx_an = self.layer.backward(dout)

        def f(x):
            return (self.layer.forward(x) * dout).sum()

        dx_num = numerical_grad(f, self.x.copy())
        assert rel_error(dx_an, dx_num).max() < TOL


# ---------------------------------------------------------------------------
# MultiHeadAttention
# ---------------------------------------------------------------------------

class TestMHA:
    def setup_method(self):
        self.layer = MultiHeadAttention(D, 2, RNG)
        self.x = RNG.normal(size=(B, T, D)).astype(DTYPE) * 0.1

    def test_dx(self):
        out = self.layer.forward(self.x)
        dout = RNG.normal(size=out.shape).astype(DTYPE) * 0.1
        dx_an = self.layer.backward(dout)

        def f(x):
            return (self.layer.forward(x) * dout).sum()

        dx_num = numerical_grad(f, self.x.copy())
        err = rel_error(dx_an, dx_num).max()
        assert err < TOL, f"MHA dx rel_error={err:.2e}"

    @pytest.mark.parametrize("name", ["W_q", "W_k", "W_v", "W_o"])
    def test_dW(self, name):
        sub = self.layer._sub_layers()[name]
        out = self.layer.forward(self.x)
        dout = RNG.normal(size=out.shape).astype(DTYPE) * 0.1
        self.layer.backward(dout)
        W = sub.params["W"].astype(DTYPE)
        sub.params["W"] = W

        def f(w):
            sub.params["W"] = w
            return (self.layer.forward(self.x) * dout).sum()

        dW_num = numerical_grad(f, W.copy())
        sub.params["W"] = W
        err = rel_error(sub.grads["W"], dW_num).max()
        assert err < TOL, f"MHA d{name} rel_error={err:.2e}"


# ---------------------------------------------------------------------------
# cross_entropy_loss
# ---------------------------------------------------------------------------

class TestCrossEntropy:
    def test_dlogits(self):
        rng = np.random.default_rng(1)
        logits = rng.normal(size=(B, T, 16)).astype(DTYPE)
        targets = rng.integers(0, 16, size=(B, T)).astype(np.int32)
        _, dlogits = cross_entropy_loss(logits, targets)

        def f(l):
            loss, _ = cross_entropy_loss(l, targets)
            return loss

        dlogits_num = numerical_grad(f, logits.copy())
        err = rel_error(dlogits, dlogits_num).max()
        assert err < TOL, f"CE dlogits rel_error={err:.2e}"
