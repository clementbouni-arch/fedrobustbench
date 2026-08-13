import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fedrobustbench.model import MLPClassifier


class TestMLPGradients(unittest.TestCase):
    def test_numerical_gradient_check(self):
        rng = np.random.default_rng(0)
        model = MLPClassifier(input_dim=6, hidden_dim=4, num_classes=3, seed=0, l2=0.0)
        x = rng.normal(size=(5, 6))
        y = rng.integers(0, 3, size=5)

        _, analytic_grad = model.loss_and_grads(x, y)

        eps = 1e-5
        params = model.get_params()
        numeric_grad = np.zeros_like(params)
        for i in range(len(params)):
            p_plus = params.copy()
            p_plus[i] += eps
            model.set_params(p_plus)
            loss_plus, _ = model.loss_and_grads(x, y)

            p_minus = params.copy()
            p_minus[i] -= eps
            model.set_params(p_minus)
            loss_minus, _ = model.loss_and_grads(x, y)

            numeric_grad[i] = (loss_plus - loss_minus) / (2 * eps)
            model.set_params(params)

        rel_error = np.linalg.norm(analytic_grad - numeric_grad) / (
            np.linalg.norm(analytic_grad) + np.linalg.norm(numeric_grad) + 1e-12
        )
        self.assertLess(rel_error, 1e-4)

    def test_param_roundtrip(self):
        model = MLPClassifier(input_dim=6, hidden_dim=4, num_classes=3, seed=0)
        params = model.get_params()
        model2 = MLPClassifier(input_dim=6, hidden_dim=4, num_classes=3, seed=1)
        model2.set_params(params)
        np.testing.assert_allclose(model2.get_params(), params)

    def test_training_reduces_loss(self):
        rng = np.random.default_rng(1)
        model = MLPClassifier(input_dim=6, hidden_dim=8, num_classes=2, seed=0)
        x = rng.normal(size=(40, 6))
        y = (x[:, 0] > 0).astype(int)
        loss_before, _ = model.loss_and_grads(x, y)
        from fedrobustbench.model import local_train
        local_train(model, x, y, epochs=20, batch_size=8, lr=0.5, seed=0)
        loss_after, _ = model.loss_and_grads(x, y)
        self.assertLess(loss_after, loss_before)


if __name__ == "__main__":
    unittest.main()
