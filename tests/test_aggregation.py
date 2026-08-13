import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fedrobustbench.aggregation import (
    fedavg, coordinate_median, trimmed_mean, krum, multi_krum, aggregate
)


class TestAggregation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        # 7 honest updates clustered near zero
        self.honest = [rng.normal(0, 0.1, size=10) for _ in range(7)]
        # 3 Byzantine updates far away
        self.byzantine = [rng.normal(0, 0.1, size=10) + 100 for _ in range(3)]
        self.all_updates = self.honest + self.byzantine

    def test_fedavg_matches_manual_average(self):
        out = fedavg(self.honest)
        expected = np.mean(np.stack(self.honest), axis=0)
        np.testing.assert_allclose(out, expected)

    def test_fedavg_is_broken_by_outliers(self):
        out = fedavg(self.all_updates)
        # A large fraction of Byzantine updates should visibly drag the mean
        self.assertGreater(np.linalg.norm(out), 5.0)

    def test_median_is_robust_to_outliers(self):
        out = coordinate_median(self.all_updates)
        honest_mean = np.mean(np.stack(self.honest), axis=0)
        self.assertLess(np.linalg.norm(out - honest_mean), 1.0)

    def test_trimmed_mean_is_robust_to_outliers(self):
        out = trimmed_mean(self.all_updates, trim_fraction=0.3)
        honest_mean = np.mean(np.stack(self.honest), axis=0)
        self.assertLess(np.linalg.norm(out - honest_mean), 1.0)

    def test_krum_selects_an_honest_update(self):
        out = krum(self.all_updates, num_byzantine=3)
        # The selected update must be exactly one of the honest vectors
        matches = [np.allclose(out, h) for h in self.honest]
        self.assertTrue(any(matches))

    def test_multi_krum_is_robust_to_outliers(self):
        out = multi_krum(self.all_updates, num_byzantine=3)
        honest_mean = np.mean(np.stack(self.honest), axis=0)
        self.assertLess(np.linalg.norm(out - honest_mean), 1.0)

    def test_aggregate_dispatch(self):
        for name in ("fedavg", "median", "trimmed_mean", "krum", "multi_krum"):
            out = aggregate(name, self.all_updates, num_byzantine=3)
            self.assertEqual(out.shape, self.all_updates[0].shape)

    def test_unknown_aggregator_raises(self):
        with self.assertRaises(ValueError):
            aggregate("not_a_real_rule", self.honest)


if __name__ == "__main__":
    unittest.main()
