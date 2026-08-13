"""Dataset loading and non-IID client partitioning.

We use scikit-learn's bundled ``digits`` dataset (8x8 grayscale images of
handwritten digits, 10 classes, 1797 samples). Unlike EMNIST/MNIST it ships
with scikit-learn and needs no network access or external download, which
makes every experiment in this repository trivially reproducible offline.

Non-IID partitioning follows the standard Dirichlet-based label-skew
protocol used in the FL literature (Hsu et al., 2019, "Measuring the
Effects of Non-Identical Data Distribution for Federated Visual
Classification"). A concentration parameter ``alpha`` controls the degree
of heterogeneity: ``alpha -> inf`` approaches IID, ``alpha -> 0`` approaches
a fully label-sharded (pathological non-IID) partition.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


@dataclass
class ClientData:
    x: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.y)


def load_dataset(test_size: float = 0.2, seed: int = 0):
    """Load and normalize the digits dataset, return train/test splits."""
    digits = load_digits()
    x = digits.data.astype(np.float64) / 16.0  # pixel range is [0, 16]
    y = digits.target.astype(np.int64)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    return (x_train, y_train), (x_test, y_test)


def partition_dirichlet(
    x: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int = 0,
    min_samples_per_client: int = 5,
) -> List[ClientData]:
    """Partition (x, y) across ``num_clients`` using a Dirichlet label-skew
    split parameterised by ``alpha``.
    """
    rng = np.random.default_rng(seed)
    num_classes = int(y.max()) + 1
    class_indices = [np.where(y == c)[0] for c in range(num_classes)]
    for idx in class_indices:
        rng.shuffle(idx)

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        idx_c = class_indices[c]
        proportions = rng.dirichlet(alpha=np.repeat(alpha, num_clients))
        # Convert proportions to cumulative split points over this class's samples
        split_points = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        splits = np.split(idx_c, split_points)
        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    # Guarantee every client has a minimum number of samples by
    # redistributing from the largest clients if necessary.
    for client_id in range(num_clients):
        while len(client_indices[client_id]) < min_samples_per_client:
            donor = int(np.argmax([len(c) for c in client_indices]))
            if donor == client_id or len(client_indices[donor]) <= min_samples_per_client:
                break
            client_indices[client_id].append(client_indices[donor].pop())

    clients = []
    for indices in client_indices:
        idx = np.array(indices, dtype=int)
        rng.shuffle(idx)
        clients.append(ClientData(x=x[idx], y=y[idx]))
    return clients


def client_label_distribution(clients: List[ClientData], num_classes: int) -> np.ndarray:
    """Return a (num_clients, num_classes) matrix of label counts, useful
    for visualising and quantifying non-IID-ness."""
    counts = np.zeros((len(clients), num_classes), dtype=int)
    for i, c in enumerate(clients):
        for label in c.y:
            counts[i, label] += 1
    return counts
