"""Offline checks of the uncovered-category evaluation."""
import unittest

import numpy as np
import pandas as pd

from scripts.evaluate_uncovered import evaluate, outcome


class FakePipeline:
    """Confident about 'known', unsure about everything else."""

    classes_ = np.array(["A", "B"])

    def predict_proba(self, texts):
        return np.array([[0.95, 0.05] if "known" in t else [0.55, 0.45] for t in texts])


def archive(rows):
    return pd.DataFrame([{"Complaint ID": str(i), "Date received": "06/01/2026", "Product": p,
                          "Consumer complaint narrative": n} for i, (p, n) in enumerate(rows)])


class UncoveredTests(unittest.TestCase):
    def test_only_uncovered_narratives_are_scored_and_repeats_are_dropped(self):
        rows = [("Debt or credit management", "a known scheme"), ("Debt or credit management", "a known scheme"),
                ("Debt or credit management", "something odd"), ("Debt or credit management", ""),
                ("Mortgage", "a known mortgage")]
        seen = pd.DataFrame({"complaint_id": [99], "narrative": ["other"]})
        result = evaluate({"june": archive(rows)}, seen, FakePipeline(), gate=lambda pipe, texts, conf: conf)
        self.assertEqual((result["n"], result["flagged"]), (2, 1))
        self.assertEqual(result["accepted_as"], {"A": 1})
        self.assertEqual(result["accepted_at_or_above_0.90"], 1)

    def test_outcome_needs_the_lower_bound_to_pass(self):
        self.assertEqual(outcome(300, 300)["outcome"], "Pass")
        self.assertEqual(outcome(92, 100)["outcome"], "Inconclusive")
        self.assertEqual(outcome(80, 100)["outcome"], "Fail")


if __name__ == "__main__":
    unittest.main()
