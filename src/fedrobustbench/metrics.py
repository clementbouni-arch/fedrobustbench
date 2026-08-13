"""Evaluation metrics for global-model quality and attack effectiveness."""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    acc = float(np.mean(y_true == y_pred))
    precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return {"accuracy": acc, "precision_macro": precision, "recall_macro": recall, "f1_macro": f1}


def attack_success_rate(
    model_predict, x_backdoor: np.ndarray, target_class: int
) -> float:
    """Fraction of backdoor-triggered test samples classified as the
    attacker's target class. Requires ``x_backdoor`` to already contain the
    trigger pattern and to exclude samples that are naturally the target
    class."""
    if len(x_backdoor) == 0:
        return 0.0
    preds = model_predict(x_backdoor)
    return float(np.mean(preds == target_class))


def model_degradation(baseline_accuracy: float, attacked_accuracy: float) -> float:
    """Relative accuracy drop caused by an attack, as a fraction of the
    baseline (attack-free) accuracy."""
    if baseline_accuracy == 0:
        return 0.0
    return (baseline_accuracy - attacked_accuracy) / baseline_accuracy
