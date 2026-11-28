# FedRobustBench

**A lightweight, reproducible benchmark for studying adversarial robustness of Federated Learning (FL) systems.**

FedRobustBench simulates federated training under data-poisoning and Byzantine (model-poisoning) attacks and measures the effect of FedAvg and robust aggregation rules (coordinate-wise median, trimmed mean, Krum, Multi-Krum) on global-model quality.

---

## 1. Origin

The research direction was initially inspired by [`Adversarial_Robustness_of_FL_systems`](https://github.com/ElnathanTiokou/Adversarial_Robustness_of_FL_systems). FedRobustBench is a separate NumPy implementation.

## 2. Research question

> Under a static, cross-device federated-learning threat model with non-IID client data, how much do data-poisoning and Byzantine model-poisoning attacks degrade a FedAvg-trained global model, and to what extent do Byzantine-robust aggregation rules (median, trimmed mean, Krum, Multi-Krum) restore accuracy as the fraction of malicious clients grows?

## 3. Threat model (summary)

See [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) for the full specification. In short: a static adversary controls a fraction `f ∈ {0, 0.1, 0.2, 0.3}` of clients and either (a) poisons their local training data, or (b) submits an arbitrary malicious parameter update directly (Byzantine setting). The defender only ever observes client updates and chooses the aggregation rule.

## 4. Attacks implemented

**Data-poisoning** (`src/fedrobustbench/attacks/data_attacks.py`)
- `label_flip` — every local label is randomly reassigned to a different class.
- `targeted_label_flip` — only one source class is relabeled to a target class (stealthier).
- `feature_noise` — Gaussian noise injected into pixel features.
- `sample_deletion` — a large fraction of local samples is dropped (free-rider / data-scarcity).
- `backdoor_trigger` — a fixed bright-pixel patch is stamped into a subset of images, relabeled to a target class (BadNets-style, Gu et al., 2017).

**Model / Byzantine poisoning** (`src/fedrobustbench/attacks/model_attacks.py`)
- `sign_flip` — submits `-5 × θ_local`: the sign inversion and scaling apply to the full locally trained parameter vector, not to its change from the global model.
- `gaussian` — replaces the update with scaled Gaussian noise.
- `zero_update` — a free-rider submits an all-zero update.
- `constant_scaling` — amplifies an otherwise-honest update to dominate the aggregate mean.

## 5. Defenses / aggregation rules implemented

`src/fedrobustbench/aggregation.py`: `fedavg`, `median` (Yin et al., 2018), `trimmed_mean` (Yin et al., 2018), `krum`, `multi_krum` (Blanchard et al., 2017).

## 6. Results

All numbers in §6.1 and §6.2 come from `results/tables/summary.csv` (30 clients, Dirichlet `alpha=0.5`, 25 rounds, 50% participation, seed 42).

### 6.1 Label-flip attack (data poisoning)

Each time a malicious client participates, its labels are redrawn at random among the wrong classes.

| Malicious fraction | FedAvg accuracy | Median accuracy | Trimmed-mean accuracy |
|---|---|---|---|
| 0.0 (baseline) | 0.9472 | – | – |
| 0.1 | 0.9500 | 0.9306 | 0.9389 |
| 0.2 | 0.9472 | 0.9361 | 0.9444 |
| 0.3 | 0.9500 | 0.9472 | 0.9389 |

No marked degradation of FedAvg is observed. Across 10 seeds, there is no clear separation between the three rules. The robust rules were not run without an attack.

![Label-flip robustness](results/figures/labelflip_robustness.png)

### 6.2 Sign-flip attack (Byzantine model poisoning)

| Malicious fraction | FedAvg accuracy | Krum accuracy | Multi-Krum accuracy |
|---|---|---|---|
| 0.0 (baseline) | 0.9472 | – | – |
| 0.1 | 0.2944 | 0.8333 | 0.9528 |
| 0.2 | 0.1000 | 0.8333 | 0.9556 |
| 0.3 | 0.1222 | 0.8250 | 0.9500 |

The parameter-level sign flip reduces FedAvg to 10.0–29.4% accuracy. Krum recovers much of the lost accuracy and Multi-Krum stays close to the attack-free baseline. Median and trimmed mean were not tested against this attack.

![Sign-flip robustness](results/figures/signflip_robustness.png)

### 6.3 Convergence behaviour

![Convergence under label-flip](results/figures/convergence_labelflip_f0.3.png)

### 6.4 Takeaways and robustness checks

- The two attacks differ in access, magnitude and mechanism, so these results do not show that model poisoning is generally stronger than data poisoning.
- The five rules cannot be ranked overall, since not every rule was tested against both attacks.
- Multi-Krum outperformed Krum in the sign-flip scenarios (reference run, and on average over 10 seeds).
- With the sign flip applied to the parameter change instead (seed 42 only), FedAvg reaches 76.1% at `f=0.1` (versus 29.4%) and 10.0% at `f=0.2` and `f=0.3`.

To reproduce the 10-seed and alternative sign-flip checks:

```bash
python experiments/robustness_checks.py .
```

These are exploratory results on one small dataset and one model (see §11).

## 7. Technology stack

- **Python ≥ 3.10**
- **NumPy** — the entire FL core (models, gradients, aggregation, attacks) is implemented directly in NumPy, so it has no dependency on any specific deep-learning or FL framework. Swapping in a PyTorch or TensorFlow model only requires implementing the same `get_params/set_params/loss_and_grads` interface used by `src/fedrobustbench/model.py`.
- **scikit-learn** — dataset loading (`digits`), train/test split, and precision/recall/F1 metrics.
- **matplotlib** — result plots.
- **pandas** *(optional)* — convenient inspection of `results/tables/*.csv`.
- **pytest / unittest** — test suite (works with plain `unittest`, `pytest` optional).

No GPU is required; a full 19-scenario experiment sweep (25 rounds each) takes about 30 seconds on a CPU.

### Installation

```bash
git clone https://github.com/<your-username>/fedrobustbench.git
cd fedrobustbench
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested on Linux and macOS; Windows works via the standard `venv` workflow above. No CUDA/GPU setup is needed.

## 8. Usage

Run the full experiment sweep (19 scenarios: baseline, label-flip × {FedAvg, median, trimmed mean} × 3 malicious fractions, sign-flip × {FedAvg, Krum, Multi-Krum} × 3 malicious fractions):

```bash
python experiments/run_experiment.py
```

This writes:
- `results/tables/summary.csv` — final-round metrics per scenario
- `results/tables/history.csv` — per-round metrics per scenario
- `results/figures/*.png` — the plots shown in §6

To experiment with a single custom scenario in Python:

```python
from fedrobustbench.data import load_dataset, partition_dirichlet
from fedrobustbench.server import run_federated_training, TrainConfig, AttackConfig

(x_train, y_train), (x_test, y_test) = load_dataset(seed=42)
clients = partition_dirichlet(x_train, y_train, num_clients=30, alpha=0.5, seed=42)

history, model, malicious = run_federated_training(
    clients, x_test, y_test, num_classes=10,
    aggregator="multi_krum",
    train_cfg=TrainConfig(num_rounds=25, seed=42),
    attack_cfg=AttackConfig(model_attack="sign_flip", malicious_fraction=0.3),
)
print(history[-1].metrics)
```

## 9. Testing

```bash
python -m unittest discover -s tests -v
# or, if pytest is installed:
pytest tests/ -v
```

20 tests cover: a numerical gradient check on the MLP backward pass, aggregator correctness/robustness properties (e.g. FedAvg is provably dragged by outliers while median/trimmed-mean/Krum/Multi-Krum are not, on a synthetic outlier fixture), and attack-specific invariants (e.g. `targeted_label_flip` only touches the intended source class; `sign_flip` output has negative dot-product with the honest update).

## 10. Project structure

```
fedrobustbench/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── docs/
│   └── THREAT_MODEL.md
├── src/fedrobustbench/
│   ├── __init__.py
│   ├── data.py            # dataset loading + Dirichlet non-IID partitioning
│   ├── model.py            # NumPy MLP: forward/backward, param (de)serialization
│   ├── aggregation.py       # FedAvg, median, trimmed mean, Krum, Multi-Krum
│   ├── metrics.py           # accuracy/precision/recall/F1, ASR, degradation
│   ├── server.py            # federated training orchestration loop
│   └── attacks/
│       ├── __init__.py
│       ├── data_attacks.py  # label flip, targeted flip, noise, deletion, backdoor
│       └── model_attacks.py # sign flip, gaussian, zero-update, constant scaling
├── experiments/
│   ├── run_experiment.py    # end-to-end experiment sweep, tables + figures
│   └── robustness_checks.py # 10 seeds + alternative sign flip
├── tests/
│   ├── test_model.py
│   ├── test_aggregation.py
│   └── test_attacks.py
└── results/
    ├── tables/{summary,history}.csv
    └── figures/*.png
```

## 11. Limitations

- Results are on one dataset (`digits`, a small, comparatively easy 10-class task), one model (a single-hidden-layer MLP), a single reference seed (plus a 10-seed check), and one client-count/participation regime; they are exploratory and should not be read as absolute robustness guarantees for other settings.
- `Krum`/`Multi-Krum` are evaluated with the true number of malicious clients sampled in each round known to the defender (a favorable assumption for the defense); robustness to a misestimated bound is not yet measured. At `f=0.3`, the condition `2b+2<n` from Krum's analysis does not hold in 2 of 25 rounds.
- Only a static, non-adaptive adversary is modeled (see `docs/THREAT_MODEL.md`).
- The backdoor attack and `attack_success_rate` metric are implemented and unit-tested but not yet included in the main experiment sweep in `experiments/run_experiment.py`.
- No differential privacy or secure-aggregation baselines are included.

## 12. Future work

- Extend the experiment sweep to the backdoor attack + attack-success-rate metric.
- Add an adaptive adversary that adjusts its attack based on the currently deployed aggregation rule.
- Add a second dataset (e.g. `sklearn`'s `fetch_openml('mnist_784')` when network access is available) and a convolutional model to test scale sensitivity.
- Sensitivity analysis for Krum/Multi-Krum when the assumed Byzantine bound is wrong.

## 13. References

- McMahan, B. et al. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data.* AISTATS.
- Blanchard, P. et al. (2017). *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent.* NeurIPS. (Krum, Multi-Krum)
- Yin, D. et al. (2018). *Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates.* ICML. (coordinate-wise median, trimmed mean)
- Li, L. et al. (2019). *RSA: Byzantine-Robust Stochastic Aggregation Methods for Distributed Learning from Heterogeneous Datasets.* AAAI. (sign-flipping attacks)
- Fang, M. et al. (2020). *Local Model Poisoning Attacks to Byzantine-Robust Federated Learning.* USENIX Security.
- Gu, T. et al. (2017). *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain.* (backdoor trigger attack)
- Hsu, T.-M. H. et al. (2019). *Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification.* (Dirichlet non-IID partitioning)

## License

MIT — see [`LICENSE`](LICENSE).
