"""A minimal two-layer MLP implemented from scratch in NumPy.

Federated averaging operates on flat parameter vectors, so the model
exposes ``get_params`` / ``set_params`` that (de)serialize all weights and
biases into a single 1-D array. This keeps the aggregation and attack code
completely framework-agnostic: it only ever manipulates NumPy vectors, so
the same aggregation/attack implementations would work unchanged with a
PyTorch or TensorFlow backend by swapping this module out.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def _one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    oh = np.zeros((len(y), num_classes))
    oh[np.arange(len(y)), y] = 1.0
    return oh


@dataclass
class MLPClassifier:
    """A single hidden-layer MLP: Linear -> ReLU -> Linear -> Softmax."""

    input_dim: int
    hidden_dim: int
    num_classes: int
    seed: int = 0
    l2: float = 1e-4

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        limit1 = np.sqrt(6.0 / (self.input_dim + self.hidden_dim))
        limit2 = np.sqrt(6.0 / (self.hidden_dim + self.num_classes))
        self.w1 = rng.uniform(-limit1, limit1, (self.input_dim, self.hidden_dim))
        self.b1 = np.zeros(self.hidden_dim)
        self.w2 = rng.uniform(-limit2, limit2, (self.hidden_dim, self.num_classes))
        self.b2 = np.zeros(self.num_classes)

    # ---- parameter (de)serialization, used by federated aggregation ----
    def get_params(self) -> np.ndarray:
        return np.concatenate(
            [self.w1.ravel(), self.b1.ravel(), self.w2.ravel(), self.b2.ravel()]
        )

    def set_params(self, flat: np.ndarray) -> None:
        i = 0
        n = self.w1.size
        self.w1 = flat[i : i + n].reshape(self.w1.shape)
        i += n
        n = self.b1.size
        self.b1 = flat[i : i + n].reshape(self.b1.shape)
        i += n
        n = self.w2.size
        self.w2 = flat[i : i + n].reshape(self.w2.shape)
        i += n
        n = self.b2.size
        self.b2 = flat[i : i + n].reshape(self.b2.shape)

    def param_shapes(self) -> List[Tuple[int, ...]]:
        return [self.w1.shape, self.b1.shape, self.w2.shape, self.b2.shape]

    # ---- forward / backward ----
    def forward(self, x: np.ndarray):
        z1 = x @ self.w1 + self.b1
        a1 = np.maximum(0, z1)  # ReLU
        z2 = a1 @ self.w2 + self.b2
        probs = _softmax(z2)
        cache = (x, z1, a1)
        return probs, cache

    def predict(self, x: np.ndarray) -> np.ndarray:
        probs, _ = self.forward(x)
        return probs.argmax(axis=1)

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray):
        n = len(y)
        probs, (x_in, z1, a1) = self.forward(x)
        y_oh = _one_hot(y, self.num_classes)
        ce = -np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0)).mean()
        reg = 0.5 * self.l2 * (np.sum(self.w1**2) + np.sum(self.w2**2))
        loss = ce + reg

        dz2 = (probs - y_oh) / n
        dw2 = a1.T @ dz2 + self.l2 * self.w2
        db2 = dz2.sum(axis=0)

        da1 = dz2 @ self.w2.T
        dz1 = da1 * (z1 > 0)
        dw1 = x_in.T @ dz1 + self.l2 * self.w1
        db1 = dz1.sum(axis=0)

        grads = np.concatenate([dw1.ravel(), db1.ravel(), dw2.ravel(), db2.ravel()])
        return loss, grads

    def clone(self) -> "MLPClassifier":
        clone = MLPClassifier(
            self.input_dim, self.hidden_dim, self.num_classes, self.seed, self.l2
        )
        clone.set_params(self.get_params())
        return clone


def local_train(
    model: MLPClassifier,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int = 0,
) -> np.ndarray:
    """Train ``model`` in place for a number of local epochs and return the
    resulting flat parameter vector (i.e. the "local update")."""
    rng = np.random.default_rng(seed)
    n = len(y)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) == 0:
                continue
            _, grads = model.loss_and_grads(x[idx], y[idx])
            params = model.get_params() - lr * grads
            model.set_params(params)
    return model.get_params()
