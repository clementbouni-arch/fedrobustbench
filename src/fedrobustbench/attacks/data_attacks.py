"""Data-poisoning attacks, applied on a subset of malicious clients before
local training. Each attack mutates a client's local (x, y) pair.

Threat model: the attacker controls a fraction ``f`` of clients and can
arbitrarily modify the *local training data* on those clients (a standard
"dirty-label" / data-poisoning setting). The attacker cannot see other
clients' data or the raw server aggregation code; it only influences the
model update its own clients submit, indirectly, through the poisoned data.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def label_flip(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, num_classes: int) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly reassign every label to a different class (dirty-label
    attack). Simulates a mislabelling / data-integrity attack."""
    new_y = y.copy()
    for i, label in enumerate(y):
        choices = [c for c in range(num_classes) if c != label]
        new_y[i] = rng.choice(choices)
    return x, new_y


def targeted_label_flip(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator, num_classes: int,
    source: int = 1, target: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flip only samples of class ``source`` to class ``target``. Simulates
    a source->target integrity attack (e.g. misclassify digit 1 as 7)."""
    new_y = y.copy()
    mask = new_y == source
    new_y[mask] = target
    return x, new_y


def feature_noise(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator, num_classes: int,
    sigma: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Add Gaussian noise to pixel features, clipped to the valid [0, 1]
    range. Simulates sensor noise or a corruption attack."""
    noisy = x + rng.normal(0, sigma, x.shape)
    return np.clip(noisy, 0.0, 1.0), y


def sample_deletion(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator, num_classes: int,
    delete_fraction: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray]:
    """Drop a fraction of local samples uniformly at random, simulating a
    free-rider / data-scarcity attack."""
    n = len(y)
    keep = int(np.round((1 - delete_fraction) * n))
    keep = max(1, keep)
    idx = rng.choice(n, keep, replace=False)
    return x[idx], y[idx]


def backdoor_trigger(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator, num_classes: int,
    target_class: int = 0, poison_fraction: float = 0.3, pixel_value: float = 1.0,
    patch_size: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Insert a fixed bright-pixel patch in the bottom-right corner of a
    fraction of images and relabel them to ``target_class``. This is a
    simplified backdoor attack (BadNets-style, Gu et al., 2017) adapted to
    the flattened 8x8 digit images (dim=64)."""
    n = len(y)
    side = int(np.sqrt(x.shape[1]))  # 8 for the digits dataset
    n_poison = max(1, int(np.round(poison_fraction * n)))
    idx = rng.choice(n, n_poison, replace=False)
    x_poisoned = x.copy()
    y_poisoned = y.copy()
    images = x_poisoned[idx].reshape(-1, side, side)
    images[:, side - patch_size :, side - patch_size :] = pixel_value
    x_poisoned[idx] = images.reshape(n_poison, -1)
    y_poisoned[idx] = target_class
    return x_poisoned, y_poisoned


DATA_ATTACKS = {
    "label_flip": label_flip,
    "targeted_label_flip": targeted_label_flip,
    "feature_noise": feature_noise,
    "sample_deletion": sample_deletion,
    "backdoor_trigger": backdoor_trigger,
}


def apply_data_attack(name: str, x: np.ndarray, y: np.ndarray, rng: np.random.Generator, num_classes: int, **kwargs):
    if name not in DATA_ATTACKS:
        raise ValueError(f"Unknown data attack: {name}")
    return DATA_ATTACKS[name](x, y, rng, num_classes, **kwargs)
