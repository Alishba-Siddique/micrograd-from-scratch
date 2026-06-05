"""Verify every gradient analytically against central-difference numerics.

Each test follows the same pattern:
  1. Define a scalar function over some inputs.
  2. Run it through Value, call .backward(), read .grad (analytical).
  3. Perturb each input by ±eps and re-run to estimate the gradient numerically.
  4. Assert they agree within tolerance.

This is exactly how PyTorch's gradcheck works under the hood.
"""
from __future__ import annotations

import math
from typing import Callable, List

import pytest

from micrograd.engine import Value
from micrograd.nn import MLP, Neuron

EPS = 1e-5
TOL = 1e-4  # central-difference is O(eps²) accurate; 1e-4 is comfortable


# ---------------------------------------------------------------------------
# Gradient checking harness
# ---------------------------------------------------------------------------

def _check(
    func: Callable[[List[Value]], Value],
    raw: List[float],
    tol: float = TOL,
) -> None:
    """Assert analytical gradients match numerical gradients for every input."""
    # Analytical
    vals = [Value(x) for x in raw]
    out = func(vals)
    out.backward()
    analytical = [v.grad for v in vals]

    # Numerical (central difference)
    def scalar_fn(xs: List[float]) -> float:
        return func([Value(x) for x in xs]).data

    for i, (a, x) in enumerate(zip(analytical, raw)):
        xs_plus = raw[:]
        xs_plus[i] += EPS
        xs_minus = raw[:]
        xs_minus[i] -= EPS
        numerical = (scalar_fn(xs_plus) - scalar_fn(xs_minus)) / (2 * EPS)

        assert abs(a - numerical) < tol, (
            f"Input[{i}]={x:.4f}: analytical={a:.8f}  numerical={numerical:.8f}  "
            f"diff={abs(a - numerical):.2e}"
        )


# ---------------------------------------------------------------------------
# Individual operations
# ---------------------------------------------------------------------------

def test_add() -> None:
    _check(lambda v: v[0] + v[1], [2.0, -3.0])


def test_add_constant() -> None:
    _check(lambda v: v[0] + 5.0, [1.5])


def test_mul() -> None:
    _check(lambda v: v[0] * v[1], [3.0, -2.0])


def test_mul_constant() -> None:
    _check(lambda v: v[0] * 7.0, [-0.5])


def test_pow_integer() -> None:
    _check(lambda v: v[0] ** 3, [2.5])


def test_pow_fractional() -> None:
    _check(lambda v: v[0] ** 0.5, [4.0])


def test_pow_negative() -> None:
    _check(lambda v: v[0] ** -2, [3.0])


def test_sub() -> None:
    _check(lambda v: v[0] - v[1], [5.0, 2.0])


def test_div() -> None:
    _check(lambda v: v[0] / v[1], [6.0, 2.0])


def test_neg() -> None:
    _check(lambda v: -v[0], [3.0])


def test_exp() -> None:
    _check(lambda v: v[0].exp(), [0.5])


def test_log() -> None:
    _check(lambda v: v[0].log(), [2.0])


def test_tanh() -> None:
    _check(lambda v: v[0].tanh(), [0.8])


def test_relu_positive() -> None:
    _check(lambda v: v[0].relu(), [1.5])


def test_relu_negative() -> None:
    # Derivative is 0 for x < 0; central difference should confirm this.
    _check(lambda v: v[0].relu(), [-1.5])


def test_sigmoid() -> None:
    _check(lambda v: v[0].sigmoid(), [0.3])


def test_sigmoid_large_positive() -> None:
    _check(lambda v: v[0].sigmoid(), [10.0])


def test_sigmoid_large_negative() -> None:
    _check(lambda v: v[0].sigmoid(), [-10.0])


# ---------------------------------------------------------------------------
# Compound expressions (chain rule)
# ---------------------------------------------------------------------------

def test_chain_tanh_of_product() -> None:
    _check(lambda v: (v[0] * v[1]).tanh(), [1.2, -0.7])


def test_chain_polynomial() -> None:
    # f(a, b) = (a^2 + b*a + 1)^2
    _check(lambda v: (v[0] ** 2 + v[1] * v[0] + 1) ** 2, [1.0, 2.0])


def test_chain_nested_activations() -> None:
    # f(a) = tanh(relu(tanh(a^2) * a) + a)
    def f(v: List[Value]) -> Value:
        a = v[0]
        return ((a ** 2).tanh() * a).relu() + a

    _check(f, [0.6])


def test_chain_log_exp() -> None:
    # f(a) = log(exp(a) + 1)   (softplus — smooth ReLU)
    _check(lambda v: (v[0].exp() + 1).log(), [1.0])


def test_chain_multiple_inputs() -> None:
    # f(a, b, c) = tanh(a*b + b^2 - c)
    _check(lambda v: (v[0] * v[1] + v[1] ** 2 - v[2]).tanh(), [0.5, -0.5, 1.0])


def test_gradient_accumulates_across_reuse() -> None:
    # When the same Value appears in multiple branches the gradient
    # should accumulate (+=) not overwrite.
    # f(a) = a * a  →  df/da = 2a
    a = Value(3.0)
    out = a * a
    out.backward()
    assert abs(a.grad - 6.0) < 1e-9, f"Expected 6.0, got {a.grad}"


def test_gradient_reuse_quadratic() -> None:
    # f(a) = a^2 + a  →  df/da = 2a + 1 = 7 for a=3
    a = Value(3.0)
    out = a * a + a
    out.backward()
    assert abs(a.grad - 7.0) < 1e-9, f"Expected 7.0, got {a.grad}"


# ---------------------------------------------------------------------------
# Neuron gradient end-to-end
# ---------------------------------------------------------------------------

def test_neuron_gradients() -> None:
    import random
    random.seed(0)
    neuron = Neuron(3, activation="tanh")

    def f(v: List[Value]) -> Value:
        return neuron(v)

    _check(f, [0.5, -0.3, 1.2])


# ---------------------------------------------------------------------------
# MLP gradient end-to-end
# ---------------------------------------------------------------------------

def test_mlp_gradients() -> None:
    import random
    random.seed(42)
    model = MLP(2, [4, 1])

    def f(v: List[Value]) -> Value:
        out = model(v)
        return out if isinstance(out, Value) else out[0]

    _check(f, [0.4, -0.6], tol=1e-3)
