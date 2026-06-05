from __future__ import annotations

import math
from typing import Callable, Set, Tuple, Union


class Value:
    """A scalar that tracks its own computation history for reverse-mode autodiff."""

    def __init__(
        self,
        data: float,
        _children: Tuple[Value, ...] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set[Value] = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def __add__(self, other: Union[Value, float, int]) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            # d(a+b)/da = 1,  d(a+b)/db = 1
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: Union[float, int]) -> Value:
        return self + other

    def __neg__(self) -> Value:
        return self * -1

    def __sub__(self, other: Union[Value, float, int]) -> Value:
        return self + (-other)

    def __rsub__(self, other: Union[float, int]) -> Value:
        return Value(other) + (-self)

    def __mul__(self, other: Union[Value, float, int]) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            # d(a*b)/da = b,  d(a*b)/db = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: Union[float, int]) -> Value:
        return self * other

    def __truediv__(self, other: Union[Value, float, int]) -> Value:
        return self * (other ** -1)

    def __rtruediv__(self, other: Union[float, int]) -> Value:
        return Value(other) * (self ** -1)

    def __pow__(self, exponent: Union[int, float]) -> Value:
        assert isinstance(exponent, (int, float)), "Exponent must be a constant scalar"
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            # d(x^n)/dx = n * x^(n-1)
            self.grad += exponent * (self.data ** (exponent - 1)) * out.grad

        out._backward = _backward
        return out

    # ------------------------------------------------------------------
    # Transcendentals
    # ------------------------------------------------------------------

    def exp(self) -> Value:
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward() -> None:
            # d(e^x)/dx = e^x = out.data
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self) -> Value:
        if self.data <= 0:
            raise ValueError(f"log of non-positive value: {self.data}")
        out = Value(math.log(self.data), (self,), "log")

        def _backward() -> None:
            # d(ln x)/dx = 1/x
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    # ------------------------------------------------------------------
    # Activations
    # ------------------------------------------------------------------

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            # d(tanh x)/dx = 1 - tanh²(x)   [sech² identity]
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward() -> None:
            # Subgradient: 1 if x > 0, 0 otherwise
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> Value:
        # numerically stable split on sign of x
        x = self.data
        if x >= 0:
            s = 1.0 / (1.0 + math.exp(-x))
        else:
            ex = math.exp(x)
            s = ex / (1.0 + ex)
        out = Value(s, (self,), "sigmoid")

        def _backward() -> None:
            # dσ/dx = σ(x)(1 - σ(x))
            self.grad += s * (1.0 - s) * out.grad

        out._backward = _backward
        return out

    # ------------------------------------------------------------------
    # Backpropagation
    # ------------------------------------------------------------------

    def backward(self) -> None:
        """Reverse-mode autodiff: propagate gradients through the entire graph."""
        topo: list[Value] = []
        visited: Set[Value] = set()

        def build_topo(v: Value) -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        self.grad = 1.0  # dL/dL = 1
        for node in reversed(topo):
            node._backward()
