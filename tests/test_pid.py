import unittest
import numpy as np

from fedpid.pid import estimate_client_profiles, profiles_to_weights, two_source_pid


class TwoSourcePIDTests(unittest.TestCase):
    def test_identical_sources_are_mostly_redundant(self):
        rng = np.random.default_rng(7)
        y = rng.integers(0, 2, size=12000)
        result = two_source_pid(y, y, y)
        self.assertGreater(result["redundancy"], 0.95)
        self.assertLess(result["unique_a"], 0.05)
        self.assertLess(result["synergy"], 0.05)

    def test_independent_noise_leaves_unique_information(self):
        rng = np.random.default_rng(11)
        y = rng.integers(0, 2, size=16000)
        noise = rng.integers(0, 2, size=16000)
        result = two_source_pid(y, y, noise)
        self.assertGreater(result["unique_a"], 0.90)
        self.assertLess(result["redundancy"], 0.08)
        self.assertLess(result["synergy"], 0.08)

    def test_xor_produces_synergy(self):
        rng = np.random.default_rng(23)
        source_a = rng.integers(0, 2, size=16000)
        source_b = rng.integers(0, 2, size=16000)
        y = np.bitwise_xor(source_a, source_b)
        result = two_source_pid(y, source_a, source_b)
        self.assertLess(result["unique_a"], 0.08)
        self.assertLess(result["redundancy"], 0.08)
        self.assertGreater(result["synergy"], 0.90)

    def test_profile_estimation_returns_non_negative_shapes(self):
        rng = np.random.default_rng(3)
        n_val = 300
        labels = rng.integers(0, 3, size=n_val)
        logits = rng.normal(size=(2, n_val, 3))
        probs = np.exp(logits)
        probs /= probs.sum(axis=2, keepdims=True)
        profiles = estimate_client_profiles(probs, labels, n_classes=3, bins=3)
        for key in ("unique", "redundant", "synergy"):
            self.assertEqual(profiles[key].shape, (2,))
            self.assertTrue(np.all(profiles[key] >= 0.0))
            self.assertTrue(np.all(np.isfinite(profiles[key])))

    def test_weights_are_normalized_and_reward_unique_information(self):
        weights = profiles_to_weights(
            unique=np.array([0.0, 0.9]),
            redundant=np.array([0.9, 0.0]),
            synergy=np.array([0.0, 0.0]),
            redundant_factor=0.1,
        )
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=8)
        self.assertGreater(weights[1], weights[0])


if __name__ == "__main__":
    unittest.main()
