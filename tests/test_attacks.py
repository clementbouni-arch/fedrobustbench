import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fedrobustbench.attacks.data_attacks import (
    label_flip, targeted_label_flip, feature_noise, sample_deletion, backdoor_trigger
)
from fedrobustbench.attacks.model_attacks import sign_flip, gaussian_attack, zero_update, constant_scaling


class TestDataAttacks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.x = self.rng.uniform(0, 1, size=(20, 64))
        self.y = self.rng.integers(0, 10, size=20)

    def test_label_flip_changes_all_labels(self):
        _, new_y = label_flip(self.x, self.y, self.rng, num_classes=10)
        self.assertTrue(np.all(new_y != self.y))

    def test_targeted_label_flip_only_touches_source_class(self):
        _, new_y = targeted_label_flip(self.x, self.y, self.rng, num_classes=10, source=1, target=7)
        untouched = self.y != 1
        np.testing.assert_array_equal(new_y[untouched], self.y[untouched])
        touched = self.y == 1
        self.assertTrue(np.all(new_y[touched] == 7))

    def test_feature_noise_stays_in_bounds(self):
        new_x, _ = feature_noise(self.x, self.y, self.rng, num_classes=10, sigma=1.0)
        self.assertTrue(np.all(new_x >= 0.0) and np.all(new_x <= 1.0))

    def test_sample_deletion_reduces_size(self):
        new_x, new_y = sample_deletion(self.x, self.y, self.rng, num_classes=10, delete_fraction=0.75)
        self.assertLess(len(new_y), len(self.y))
        self.assertAlmostEqual(len(new_y), 5, delta=1)

    def test_backdoor_trigger_relabels_poisoned_samples(self):
        new_x, new_y = backdoor_trigger(self.x, self.y, self.rng, num_classes=10, target_class=3, poison_fraction=0.5)
        changed = new_y == 3
        self.assertGreaterEqual(changed.sum(), 1)


class TestModelAttacks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.honest = self.rng.normal(0, 1, size=50)

    def test_sign_flip_opposes_honest_direction(self):
        out = sign_flip(None, self.rng, self.honest, multiplier=2.0)
        dot = np.dot(out, self.honest)
        self.assertLess(dot, 0)

    def test_zero_update_is_zero(self):
        out = zero_update(None, self.rng, self.honest)
        np.testing.assert_allclose(out, np.zeros_like(self.honest))

    def test_constant_scaling_preserves_direction(self):
        out = constant_scaling(None, self.rng, self.honest, scale=5.0)
        cosine = np.dot(out, self.honest) / (np.linalg.norm(out) * np.linalg.norm(self.honest))
        self.assertAlmostEqual(cosine, 1.0, places=5)

    def test_gaussian_attack_has_no_correlation_guarantee(self):
        out = gaussian_attack(None, self.rng, self.honest, sigma=3.0)
        self.assertEqual(out.shape, self.honest.shape)


if __name__ == "__main__":
    unittest.main()
