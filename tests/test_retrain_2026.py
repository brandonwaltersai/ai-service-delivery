"""Offline tests of the retraining study's selection and comparison rules."""
import unittest

import numpy as np

from scripts.retrain_2026 import choose, intervals


def candidate(rows, macro_f1, ece):
    return {"rows": rows, "macro_f1": macro_f1, "ece": ece}


class RetrainingRuleTests(unittest.TestCase):
    def test_choice_prefers_smaller_data_then_calibration_within_tolerance(self):
        best, bigger = candidate(200, 0.780, 0.07), candidate(300, 0.779, 0.01)
        calibrated, too_low = candidate(200, 0.776, 0.02), candidate(100, 0.774, 0.01)
        self.assertIs(choose([best, bigger, calibrated, too_low]), calibrated)

    def test_gain_interval_is_paired(self):
        y = np.array(["a", "b"] * 100)
        wrong = np.where(np.arange(200) < 40, "b", y)
        everything = np.ones(200, bool)
        self.assertEqual(intervals(y, y, y, everything)["macro_f1_gain"], [0.0, 0.0])
        self.assertGreater(intervals(y, wrong, y, everything)["macro_f1_gain"][0], 0)


if __name__ == "__main__":
    unittest.main()
