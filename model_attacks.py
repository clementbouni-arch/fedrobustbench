"""Model-poisoning (Byzantine) attacks. These act directly on the flat
parameter *update* a malicious client would otherwise submit to the
server, simulating an attacker with full control over the client's
software stack (a stronger threat model than data poisoning).
"""
from __future__ import annotations

import numpy as np


def sign_flip(update: np.ndarray, rng: np.random.Generator, honest_update: np.ndarray, multiplier: float = 5.0) -> np.ndarray:
    """Negate and scale the vector passed in. In server.py this is the full
    locally trained parameter vector, not its change from the global model."""
    return -multiplier * honest_update


def gaussian_attack(update: np.ndarray, rng: np.random.Generator, honest_update: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """Replace the update with pure Gaussian noise of comparable scale."""
    scale = sigma * (np.std(honest_update) + 1e-8)
    return rng.normal(0, scale, size=honest_update.shape)


def zero_update(update: np.ndarray, rng: np.random.Generator, honest_update: np.ndarray) -> np.ndarray:
    """Free-rider attack: submit an all-zero update (contribute nothing
    while still consuming server resources / diluting the aggregate)."""
    return np.zeros_like(honest_update)


def constant_scaling(update: np.ndarray, rng: np.random.Generator, honest_update: np.ndarray, scale: float = 10.0) -> np.ndarray:
    """Scale up an otherwise-honest update to dominate the aggregate mean
    (used e.g. to amplify a backdoor implanted via data poisoning)."""
    return scale * honest_update


MODEL_ATTACKS = {
    "sign_flip": sign_flip,
    "gaussian": gaussian_attack,
    "zero_update": zero_update,
    "constant_scaling": constant_scaling,
}


def apply_model_attack(name: str, rng: np.random.Generator, honest_update: np.ndarray, **kwargs) -> np.ndarray:
    if name not in MODEL_ATTACKS:
        raise ValueError(f"Unknown model attack: {name}")
    return MODEL_ATTACKS[name](None, rng, honest_update, **kwargs)
