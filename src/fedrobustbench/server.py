"""Federated-learning orchestration loop.

``run_federated_training`` drives ``num_rounds`` of:
  1. client sampling
  2. local training on each sampled client (with data attacks applied to
     malicious clients before training)
  3. update poisoning for malicious clients (model attacks, applied to the
     locally trained update before it reaches the server)
  4. server-side aggregation (FedAvg or a Byzantine-robust rule)
  5. global-model evaluation on the held-out test set

Malicious clients are selected once per experiment (a fixed, static set of
compromised devices), matching the common "static adversary" threat model
used in FL robustness literature.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from .aggregation import aggregate
from .attacks import apply_data_attack, apply_model_attack
from .data import ClientData
from .metrics import classification_metrics
from .model import MLPClassifier, local_train


@dataclass
class AttackConfig:
    data_attack: Optional[str] = None
    data_attack_kwargs: Dict = field(default_factory=dict)
    model_attack: Optional[str] = None
    model_attack_kwargs: Dict = field(default_factory=dict)
    malicious_fraction: float = 0.0


@dataclass
class TrainConfig:
    num_rounds: int = 30
    clients_per_round_fraction: float = 0.3
    local_epochs: int = 2
    batch_size: int = 8
    lr: float = 0.2
    seed: int = 0


@dataclass
class RoundResult:
    round: int
    metrics: Dict[str, float]
    num_attackers_participating: int


def select_malicious_clients(num_clients: int, fraction: float, seed: int) -> set:
    rng = np.random.default_rng(seed)
    n_mal = int(np.round(fraction * num_clients))
    return set(rng.choice(num_clients, n_mal, replace=False).tolist())


def run_federated_training(
    clients: List[ClientData],
    x_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    aggregator: str,
    train_cfg: TrainConfig,
    attack_cfg: AttackConfig,
    num_byzantine_assumed: int = 0,
    trim_fraction: float = 0.2,
) -> List[RoundResult]:
    rng = np.random.default_rng(train_cfg.seed)
    input_dim = clients[0].x.shape[1]
    global_model = MLPClassifier(input_dim=input_dim, hidden_dim=32, num_classes=num_classes, seed=train_cfg.seed)

    malicious_clients = select_malicious_clients(
        len(clients), attack_cfg.malicious_fraction, seed=train_cfg.seed + 999
    )

    history: List[RoundResult] = []
    n_selected = max(1, int(np.round(train_cfg.clients_per_round_fraction * len(clients))))

    for round_idx in range(train_cfg.num_rounds):
        selected = rng.choice(len(clients), n_selected, replace=False)
        updates = []
        weights = []
        n_attackers_this_round = 0

        for client_id in selected:
            client = clients[client_id]
            x, y = client.x, client.y

            is_malicious = client_id in malicious_clients
            if is_malicious and attack_cfg.data_attack is not None:
                x, y = apply_data_attack(
                    attack_cfg.data_attack, x, y, rng, num_classes, **attack_cfg.data_attack_kwargs
                )

            local_model = global_model.clone()
            honest_update = local_train(
                local_model, x, y,
                epochs=train_cfg.local_epochs,
                batch_size=train_cfg.batch_size,
                lr=train_cfg.lr,
                seed=train_cfg.seed + round_idx * 10007 + int(client_id),
            )

            if is_malicious and attack_cfg.model_attack is not None:
                n_attackers_this_round += 1
                update = apply_model_attack(
                    attack_cfg.model_attack, rng, honest_update, **attack_cfg.model_attack_kwargs
                )
            else:
                if is_malicious:
                    n_attackers_this_round += 1
                update = honest_update

            updates.append(update)
            weights.append(len(y))

        n_byz = num_byzantine_assumed if num_byzantine_assumed else n_attackers_this_round
        new_params = aggregate(
            aggregator, updates, weights=weights, num_byzantine=n_byz, trim_fraction=trim_fraction
        )
        global_model.set_params(new_params)

        preds = global_model.predict(x_test)
        metrics = classification_metrics(y_test, preds)
        history.append(RoundResult(round=round_idx, metrics=metrics, num_attackers_participating=n_attackers_this_round))

    return history, global_model, malicious_clients
