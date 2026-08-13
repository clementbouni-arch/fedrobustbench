# Threat Model

## System model

- A central server coordinates `N` clients over `T` synchronous federated
  rounds using the standard FedAvg protocol (McMahan et al., 2017): each
  round, a subset of clients receives the current global model, trains it
  locally for `E` epochs, and returns a parameter update; the server
  aggregates the updates into a new global model.
- Data is distributed across clients in a **non-IID** fashion using a
  Dirichlet label-skew partition (concentration `alpha`), which is
  necessary for results to be representative of real cross-device FL
  deployments rather than an easier IID setting.

## Adversary

- **Capability.** The adversary controls a fixed fraction `f` of the `N`
  clients, chosen once at the start of the experiment (a *static*
  adversary, as opposed to an adaptive one that changes each round). This
  is the standard assumption in the Byzantine-robust FL literature
  (Blanchard et al., 2017; Yin et al., 2018).
- **Knowledge.** The adversary knows the current global model at the start
  of each round (it is broadcast to all clients) but does not see other
  clients' private data or updates before the server aggregates them
  (no round-level collusion oracle).
- **Two attack surfaces are modelled separately:**
  1. **Data poisoning** — the attacker modifies the *training data* on
     compromised clients (label flipping, targeted flipping, feature
     noise, sample deletion, backdoor triggers) and lets standard local
     training run on the poisoned data.
  2. **Model / Byzantine poisoning** — the attacker has full control of the
     compromised client's software stack and submits an arbitrary update
     (sign-flip, Gaussian noise, zero/free-rider, constant scaling),
     independent of what local training would have produced.
- **Goal.** Two adversarial objectives are studied:
  - *Untargeted (availability) attacks* aim to degrade overall global-model
    accuracy (sign-flip, Gaussian, label-flip).
  - *Targeted (integrity) attacks* aim to force specific misclassifications
    while preserving overall accuracy, to stay stealthy (targeted label
    flip, backdoor trigger + attack success rate metric).

## Defender

- The defender only sees the (possibly poisoned) client updates delivered
  to the server; it does not have access to raw client data (this is the
  entire premise of FL) or to ground-truth labels for who is malicious.
- The defender chooses the aggregation rule (FedAvg, coordinate-wise
  median, trimmed mean, Krum, Multi-Krum). Byzantine-robust rules that
  require an assumed bound on the number of attackers (`Krum`,
  `Multi-Krum`) are given the *true* number of malicious clients in this
  benchmark's default configuration, which is a best case for the defense;
  `results/tables/summary.csv` reports this explicitly so readers can judge
  sensitivity to a misestimated bound in follow-up experiments.

## Explicit non-goals / limitations

- No secure aggregation, differential privacy, or communication-level
  attacks (e.g. man-in-the-middle) are modelled — the focus is purely on
  the statistical robustness of the aggregation rule against poisoned
  updates.
- The adversary is static across rounds; adaptive/collusive strategies
  that adjust the poisoning magnitude based on the current aggregation
  rule are out of scope for this version (see `README.md` → Future Work).
