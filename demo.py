"""Train a tiny MLP on 2-D moons data and visualise the result.

Outputs
-------
plots/loss_curve.png        – training loss over epochs
plots/decision_boundary.png – learned decision boundary with data points
"""
from __future__ import annotations

import random
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from micrograd.engine import Value
from micrograd.nn import MLP

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def make_moons(n_samples: int = 200, noise: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
    """Two interleaving half-circles; labels are -1 and +1 for hinge loss."""
    rng = np.random.default_rng(SEED)
    n = n_samples // 2
    theta = rng.uniform(0, math.pi, n)

    # Upper arc (label -1)
    upper = np.column_stack([np.cos(theta), np.sin(theta)])
    # Lower arc shifted right and down (label +1)
    lower = np.column_stack([1.0 - np.cos(theta), 0.5 - np.sin(theta)])

    X = np.vstack([upper, lower]) + rng.normal(0, noise, (n_samples, 2))
    y = np.array([-1.0] * n + [1.0] * n)
    return X, y


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def hinge_loss(
    model: MLP,
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 1e-4,
) -> Tuple[Value, float]:
    """SVM max-margin (hinge) loss with L2 regularisation.

    For each sample:  loss_i = max(0, 1 - y_i * score_i)
    A score in [-inf, inf]; correct with margin ≥1 contributes 0 loss.
    """
    scores: List[Value] = []
    for xi in X:
        inp = [Value(float(v)) for v in xi]
        out = model(inp)
        scores.append(out if isinstance(out, Value) else out[0])

    # Per-sample hinge loss
    losses = [(1.0 - yi * si).relu() for yi, si in zip(y.tolist(), scores)]
    data_loss: Value = sum(losses) * (1.0 / len(losses))  # type: ignore[assignment]

    # L2 regularisation – keeps weights from exploding
    reg_loss: Value = sum(p * p for p in model.parameters()) * l2  # type: ignore[assignment]

    total: Value = data_loss + reg_loss

    preds = [s.data for s in scores]
    accuracy = sum((yi > 0) == (pi > 0) for yi, pi in zip(y.tolist(), preds)) / len(y)
    return total, accuracy


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    model: MLP,
    X: np.ndarray,
    y: np.ndarray,
    n_epochs: int = 100,
    lr_start: float = 0.1,
    lr_end: float = 0.01,
) -> List[float]:
    loss_history: List[float] = []

    for epoch in range(n_epochs):
        loss, acc = hinge_loss(model, X, y)

        model.zero_grad()
        loss.backward()

        # Linear learning-rate decay
        lr = lr_start + (lr_end - lr_start) * epoch / n_epochs
        for p in model.parameters():
            p.data -= lr * p.grad

        loss_history.append(loss.data)
        if epoch % 10 == 0 or epoch == n_epochs - 1:
            print(f"epoch {epoch:3d}  loss={loss.data:.4f}  acc={acc:.1%}  lr={lr:.4f}")

    return loss_history


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_loss(history: List[float], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history, linewidth=2, color="#2c7bb6")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Hinge loss")
    ax.set_title("Training loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_boundary(
    model: MLP,
    X: np.ndarray,
    y: np.ndarray,
    out_path: Path,
    resolution: int = 300,
) -> None:
    x_min, x_max = X[:, 0].min() - 0.3, X[:, 0].max() + 0.3
    y_min, y_max = X[:, 1].min() - 0.3, X[:, 1].max() + 0.3

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    scores = np.array([
        model([Value(float(xi)), Value(float(yi))]).data  # type: ignore[union-attr]
        for xi, yi in grid
    ])
    zz = scores.reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.contourf(xx, yy, zz, levels=50, cmap="RdBu", alpha=0.7)
    ax.contour(xx, yy, zz, levels=[0], colors="black", linewidths=1.5)

    colors = ["#d7191c" if yi < 0 else "#2c7bb6" for yi in y]
    ax.scatter(X[:, 0], X[:, 1], c=colors, edgecolors="white", linewidths=0.5, s=40, zorder=3)

    ax.set_title("Decision boundary (red vs. blue)")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    plots = Path("plots")
    plots.mkdir(exist_ok=True)

    X, y = make_moons(n_samples=200, noise=0.15)
    print(f"Dataset: {X.shape[0]} samples, {(y == -1).sum()} class-1, {(y == 1).sum()} class+1\n")

    # 2 inputs → 16 → 16 → 1 output (linear), tanh hidden activations
    model = MLP(n_inputs=2, layer_sizes=[16, 16, 1], activation="tanh")
    n_params = len(model.parameters())
    print(f"Model: {n_params} parameters\n")
    print(model)
    print()

    history = train(model, X, y, n_epochs=100)

    _, final_acc = hinge_loss(model, X, y)
    print(f"\nFinal training accuracy: {final_acc:.1%}")

    plot_loss(history, plots / "loss_curve.png")
    plot_boundary(model, X, y, plots / "decision_boundary.png")
