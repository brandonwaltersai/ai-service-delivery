"""Offline checks of the assessment arithmetic and model parity."""
import unittest

import joblib
import numpy as np

from scripts.assess_reliability import ece, fit_temperature, model, rescale, selective, threshold_for_accuracy
from src.train import MODEL_PATH


class AssessmentTests(unittest.TestCase):
    def test_assessed_model_matches_trained_release(self):
        released = joblib.load(MODEL_PATH)["pipeline"]
        for name, step in model().named_steps.items():
            self.assertEqual(step.get_params(), released.named_steps[name].get_params())

    def test_ece(self):
        conf = np.array([0.9, 0.9, 0.2, 0.2])
        self.assertAlmostEqual(ece(conf, np.array([True, True, False, False])), 0.15)

    def test_selective(self):
        result = selective(np.array([0.9, 0.8, 0.35, 0.1]), np.array([True, False, True, False]), 0.35)
        self.assertEqual(result["coverage"], 0.75)  # threshold itself is accepted, as in the API
        self.assertEqual(result["accepted_accuracy"], 0.6667)
        self.assertEqual(result["errors_caught"], 0.5)

    def test_threshold_keeps_ties_together(self):
        conf = np.array([0.9, 0.5, 0.5, 0.1])
        correct = np.array([True, True, False, False])
        self.assertEqual(threshold_for_accuracy(conf, correct, 0.9), 0.9)
        self.assertIsNone(threshold_for_accuracy(conf, ~correct, 0.9))

    def test_temperature_recovers_known_scale(self):
        rng = np.random.default_rng(0)
        truth = rescale(rng.dirichlet(np.ones(3), 20000), 1)
        target = np.array([rng.choice(3, p=row) for row in truth])
        self.assertAlmostEqual(fit_temperature(rescale(truth, 2), target), 0.5, delta=0.03)


if __name__ == "__main__":
    unittest.main()
