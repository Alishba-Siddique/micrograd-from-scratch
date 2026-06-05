from __future__ import annotations

import random
from typing import List, Sequence, Union

from micrograd.engine import Value


class Module:
    """Base class for all network components."""

    def parameters(self) -> List[Value]:
        return []

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    """Single neuron: activation(w·x + b)."""

    def __init__(self, n_inputs: int, activation: str = "relu") -> None:
        self.w: List[Value] = [Value(random.uniform(-1.0, 1.0)) for _ in range(n_inputs)]
        self.b: Value = Value(0.0)
        self.activation = activation

    def __call__(self, x: Sequence[Union[Value, float]]) -> Value:
        pre = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.activation == "tanh":
            return pre.tanh()
        if self.activation == "relu":
            return pre.relu()
        if self.activation == "sigmoid":
            return pre.sigmoid()
        return pre  # linear

    def parameters(self) -> List[Value]:
        return self.w + [self.b]

    def __repr__(self) -> str:
        return f"Neuron(in={len(self.w)}, act={self.activation!r})"


class Layer(Module):
    """Fully-connected layer: a list of neurons reading the same input."""

    def __init__(self, n_inputs: int, n_outputs: int, activation: str = "relu") -> None:
        self.neurons: List[Neuron] = [Neuron(n_inputs, activation) for _ in range(n_outputs)]

    def __call__(self, x: Sequence[Union[Value, float]]) -> List[Value]:
        return [n(x) for n in self.neurons]

    def parameters(self) -> List[Value]:
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self) -> str:
        return f"Layer([{', '.join(repr(n) for n in self.neurons)}])"


class MLP(Module):
    """Multi-layer perceptron.

    Hidden layers use `activation`; the final layer is always linear so the
    caller controls what loss function to use.
    """

    def __init__(
        self,
        n_inputs: int,
        layer_sizes: List[int],
        activation: str = "tanh",
    ) -> None:
        sizes = [n_inputs] + layer_sizes
        self.layers: List[Layer] = [
            Layer(
                sizes[i],
                sizes[i + 1],
                activation if i < len(layer_sizes) - 1 else "linear",
            )
            for i in range(len(layer_sizes))
        ]

    def __call__(self, x: Sequence[Union[Value, float]]) -> Union[Value, List[Value]]:
        out: Union[List[Value], Sequence[Union[Value, float]]] = x
        for layer in self.layers:
            out = layer(out)
        # Unwrap single-output network to a scalar
        return out[0] if len(out) == 1 else list(out)

    def parameters(self) -> List[Value]:
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self) -> str:
        return f"MLP(\n  " + "\n  ".join(repr(l) for l in self.layers) + "\n)"
