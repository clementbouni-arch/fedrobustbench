"""Server-side aggregation strategies.

Each function takes a list of flat client parameter/update vectors (and
optionally per-client sample counts for weighting) and returns a single
aggregated vector. All robust rules operate purely on the vectors, so they
are attack- and model-agnostic.

Implemented rules
------------------
- ``fedavg``:      sample-size-weighted average (McMahan et al., 2017).
- ``median``:      coordinate-wise median (Yin et al., 2018).
- ``trimmed_mean``: coordinate-wise trimmed mean (Yin et al., 2018).
- ``krum``:        Krum (Blanchard et al., 2017) - selects the single
                    client update closest to its neighbours.
- ``multi_krum``:  Multi-Krum, averages the ``m`` Krum-selected updates.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np


def fedavg(updates: List[np.ndarray], weights: Optional[List[float]] = None) -> np.ndarray:
    updates = np.stack(updates, axis=0)
    if weights is None:
        weights = np.ones(len(updates)) / len(updates)
    else:
        weights = np.asarray(weights, dtype=float)
        weights = weights / weights.sum()
    return np.average(updates, axis=0, weights=weights)


def coordinate_median(updates: List[np.ndarray]) -> np.ndarray:
    return np.median(np.stack(updates, axis=0), axis=0)


def trimmed_mean(updates: List[np.ndarray], trim_fraction: float = 0.2) -> np.ndarray:
    stacked = np.stack(updates, axis=0)
    n = stacked.shape[0]
    k = int(np.floor(trim_fraction * n))
    sorted_vals = np.sort(stacked, axis=0)
    if k > 0:
        trimmed = sorted_vals[k : n - k]
    else:
        trimmed = sorted_vals
    if trimmed.shape[0] == 0:
        trimmed = sorted_vals  # fall back if trimming removed everything
    return trimmed.mean(axis=0)


def _pairwise_sq_dists(stacked: np.ndarray) -> np.ndarray:
    # (n, n) matrix of squared Euclidean distances between updates
    sq_norms = np.sum(stacked**2, axis=1)
    dists = sq_norms[:, None] + sq_norms[None, :] - 2 * stacked @ stacked.T
    np.fill_diagonal(dists, np.inf)
    return np.maximum(dists, 0)


def krum(updates: List[np.ndarray], num_byzantine: int) -> np.ndarray:
    """Select the single client update with the smallest sum of squared
    distances to its ``n - f - 2`` closest neighbours, where ``f`` is the
    assumed (upper-bound) number of Byzantine clients."""
    stacked = np.stack(updates, axis=0)
    n = stacked.shape[0]
    k = max(1, n - num_byzantine - 2)
    dists = _pairwise_sq_dists(stacked)
    scores = np.sort(dists, axis=1)[:, :k].sum(axis=1)
    best = int(np.argmin(scores))
    return stacked[best]


def multi_krum(updates: List[np.ndarray], num_byzantine: int, m: Optional[int] = None) -> np.ndarray:
    stacked = np.stack(updates, axis=0)
    n = stacked.shape[0]
    k = max(1, n - num_byzantine - 2)
    if m is None:
        m = max(1, n - num_byzantine)
    dists = _pairwise_sq_dists(stacked)
    scores = np.sort(dists, axis=1)[:, :k].sum(axis=1)
    selected = np.argsort(scores)[:m]
    return stacked[selected].mean(axis=0)


AGGREGATORS = {
    "fedavg": fedavg,
    "median": coordinate_median,
    "trimmed_mean": trimmed_mean,
    "krum": krum,
    "multi_krum": multi_krum,
}


def aggregate(
    name: str,
    updates: List[np.ndarray],
    weights: Optional[List[float]] = None,
    num_byzantine: int = 0,
    trim_fraction: float = 0.2,
) -> np.ndarray:
    if name == "fedavg":
        return fedavg(updates, weights)
    if name == "median":
        return coordinate_median(updates)
    if name == "trimmed_mean":
        return trimmed_mean(updates, trim_fraction)
    if name == "krum":
        return krum(updates, num_byzantine)
    if name == "multi_krum":
        return multi_krum(updates, num_byzantine)
    raise ValueError(f"Unknown aggregator: {name}")
