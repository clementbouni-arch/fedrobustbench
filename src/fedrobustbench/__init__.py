"""FedRobustBench: a lightweight, dependency-minimal framework for studying
adversarial robustness of Federated Learning (FL) systems.

The package intentionally avoids heavyweight FL frameworks (e.g.
TensorFlow-Federated) in favour of a small, fully transparent NumPy core.
Every gradient, aggregation rule and attack is implemented explicitly so
that the mechanics of Byzantine-robust federated learning are auditable
line by line.
"""

__version__ = "0.1.0"
