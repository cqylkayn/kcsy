import unittest
import numpy as np

from fedpid import ExperimentConfig, make_synthetic_data, run_method


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.data = make_synthetic_data(seed=0)
        self.config = ExperimentConfig(rounds=4, clients_per_round=4)

    def test_synthetic_data_shapes(self):
        self.assertEqual(len(self.data.client_x), 10)
        self.assertEqual(self.data.val_x.shape, (1600, 8))
        self.assertEqual(len(self.data.client_speeds), 10)
        self.assertTrue(np.all(self.data.client_sizes > 0))

    def test_pid_run_is_deterministic(self):
        first = run_method("fedpid", self.data, self.config, seed=5)
        second = run_method("fedpid", self.data, self.config, seed=5)
        np.testing.assert_allclose(first.accuracy, second.accuracy)
        self.assertEqual(first.cumulative_samples, second.cumulative_samples)

    def test_combined_run_produces_valid_weights(self):
        result = run_method("fedbalancer_fedpid", self.data, self.config, seed=2)
        self.assertEqual(len(result.accuracy), self.config.rounds)
        self.assertTrue(0.0 <= result.final_accuracy <= 1.0)
        for entry in result.weight_history:
            weights = np.asarray(entry["weights"], dtype=float)
            self.assertEqual(weights.shape[0], len(entry["clients"]))
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=8)
            self.assertTrue(np.all(weights > 0.0))


if __name__ == "__main__":
    unittest.main()
