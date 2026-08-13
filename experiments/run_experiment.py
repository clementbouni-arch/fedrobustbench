"""Run the full experimental suite for FedRobustBench and save results.

Usage
-----
    python experiments/run_experiment.py

Produces
--------
    results/tables/summary.csv    - final-round metrics for every scenario
    results/tables/history.csv    - per-round metrics for every scenario
    results/figures/*.png         - accuracy-vs-round and robustness plots

This script only reports numbers actually computed by running the
simulation below; nothing here is hand-typed or fabricated.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fedrobustbench.data import load_dataset, partition_dirichlet
from fedrobustbench.server import AttackConfig, TrainConfig, run_federated_training

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
NUM_CLIENTS = 30
NUM_CLASSES = 10
SEED = 42


def build_scenarios():
    scenarios = []
    scenarios.append(dict(name="baseline_no_attack", aggregator="fedavg", attack=AttackConfig()))

    for frac in (0.1, 0.2, 0.3):
        scenarios.append(dict(
            name=f"labelflip_fedavg_f{frac}",
            aggregator="fedavg",
            attack=AttackConfig(data_attack="label_flip", malicious_fraction=frac),
        ))
        scenarios.append(dict(
            name=f"labelflip_median_f{frac}",
            aggregator="median",
            attack=AttackConfig(data_attack="label_flip", malicious_fraction=frac),
        ))
        scenarios.append(dict(
            name=f"labelflip_trimmedmean_f{frac}",
            aggregator="trimmed_mean",
            attack=AttackConfig(data_attack="label_flip", malicious_fraction=frac),
        ))

    for frac in (0.1, 0.2, 0.3):
        scenarios.append(dict(
            name=f"signflip_fedavg_f{frac}",
            aggregator="fedavg",
            attack=AttackConfig(model_attack="sign_flip", malicious_fraction=frac),
        ))
        scenarios.append(dict(
            name=f"signflip_krum_f{frac}",
            aggregator="krum",
            attack=AttackConfig(model_attack="sign_flip", malicious_fraction=frac),
        ))
        scenarios.append(dict(
            name=f"signflip_multikrum_f{frac}",
            aggregator="multi_krum",
            attack=AttackConfig(model_attack="sign_flip", malicious_fraction=frac),
        ))

    return scenarios


def main():
    os.makedirs(os.path.join(RESULTS_DIR, "tables"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "figures"), exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_dataset(seed=SEED)
    clients = partition_dirichlet(x_train, y_train, NUM_CLIENTS, alpha=0.5, seed=SEED)

    train_cfg = TrainConfig(num_rounds=25, clients_per_round_fraction=0.5, local_epochs=3, batch_size=8, lr=0.3, seed=SEED)

    scenarios = build_scenarios()
    summary_rows = []
    history_rows = []

    for sc in scenarios:
        t0 = time.time()
        history, global_model, malicious = run_federated_training(
            clients, x_test, y_test, NUM_CLASSES,
            aggregator=sc["aggregator"],
            train_cfg=train_cfg,
            attack_cfg=sc["attack"],
        )
        elapsed = time.time() - t0
        final = history[-1].metrics
        summary_rows.append({
            "scenario": sc["name"],
            "aggregator": sc["aggregator"],
            "malicious_fraction": sc["attack"].malicious_fraction,
            "data_attack": sc["attack"].data_attack or "none",
            "model_attack": sc["attack"].model_attack or "none",
            "final_accuracy": final["accuracy"],
            "final_precision_macro": final["precision_macro"],
            "final_recall_macro": final["recall_macro"],
            "final_f1_macro": final["f1_macro"],
            "training_time_sec": round(elapsed, 3),
        })
        for r in history:
            history_rows.append({
                "scenario": sc["name"],
                "round": r.round,
                "accuracy": r.metrics["accuracy"],
                "f1_macro": r.metrics["f1_macro"],
            })
        print(f"[{sc['name']:35s}] acc={final['accuracy']:.4f}  f1={final['f1_macro']:.4f}  ({elapsed:.1f}s)")

    # --- write tables ---
    summary_path = os.path.join(RESULTS_DIR, "tables", "summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    history_path = os.path.join(RESULTS_DIR, "tables", "history.csv")
    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    # --- figure 1: label-flip robustness across aggregators ---
    fig, ax = plt.subplots(figsize=(7, 5))
    for agg in ("fedavg", "median", "trimmed_mean"):
        fracs, accs = [], []
        for row in summary_rows:
            if row["data_attack"] == "label_flip" and row["aggregator"] == agg:
                fracs.append(row["malicious_fraction"])
                accs.append(row["final_accuracy"])
        base_acc = [r["final_accuracy"] for r in summary_rows if r["scenario"] == "baseline_no_attack"][0]
        fracs = [0.0] + fracs
        accs = [base_acc] + accs
        order = np.argsort(fracs)
        fracs = np.array(fracs)[order]
        accs = np.array(accs)[order]
        ax.plot(fracs, accs, marker="o", label=agg)
    ax.set_xlabel("Fraction of malicious clients")
    ax.set_ylabel("Final test accuracy")
    ax.set_title("Label-flip attack: accuracy vs. malicious fraction")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "figures", "labelflip_robustness.png"), dpi=150)
    plt.close(fig)

    # --- figure 2: sign-flip robustness across aggregators ---
    fig, ax = plt.subplots(figsize=(7, 5))
    for agg in ("fedavg", "krum", "multi_krum"):
        fracs, accs = [], []
        for row in summary_rows:
            if row["model_attack"] == "sign_flip" and row["aggregator"] == agg:
                fracs.append(row["malicious_fraction"])
                accs.append(row["final_accuracy"])
        base_acc = [r["final_accuracy"] for r in summary_rows if r["scenario"] == "baseline_no_attack"][0]
        fracs = [0.0] + fracs
        accs = [base_acc] + accs
        order = np.argsort(fracs)
        fracs = np.array(fracs)[order]
        accs = np.array(accs)[order]
        ax.plot(fracs, accs, marker="o", label=agg)
    ax.set_xlabel("Fraction of malicious clients")
    ax.set_ylabel("Final test accuracy")
    ax.set_title("Sign-flip (Byzantine) attack: accuracy vs. malicious fraction")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "figures", "signflip_robustness.png"), dpi=150)
    plt.close(fig)

    # --- figure 3: convergence curves for f=0.3 ---
    fig, ax = plt.subplots(figsize=(7, 5))
    target_scenarios = ["baseline_no_attack", "labelflip_fedavg_f0.3", "labelflip_median_f0.3", "labelflip_trimmedmean_f0.3"]
    for name in target_scenarios:
        rounds = [r["round"] for r in history_rows if r["scenario"] == name]
        accs = [r["accuracy"] for r in history_rows if r["scenario"] == name]
        ax.plot(rounds, accs, label=name)
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Convergence under label-flip attack (30% malicious)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "figures", "convergence_labelflip_f0.3.png"), dpi=150)
    plt.close(fig)

    print(f"\nWrote {summary_path}")
    print(f"Wrote {history_path}")
    print(f"Wrote figures to {os.path.join(RESULTS_DIR, 'figures')}")


if __name__ == "__main__":
    main()
