"""Offline tests of the archive evaluation with a tiny synthetic classifier."""
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from scripts.evaluate_archive import evaluate, read_archive, select_unseen

HOME = "mortgage home payment loan escrow servicer"
CARD = "card fraud charge credit statement bank"


def archive(rows):
    return pd.DataFrame(rows, columns=["Complaint ID", "Date received", "Product", "Consumer complaint narrative"])


class ArchiveEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.seen = pd.DataFrame({"complaint_id": [1, 2], "label": ["Mortgage", "Credit card"],
                                  "narrative": [HOME, CARD]})

    def test_selection_reports_every_excluded_row(self):
        rows = [(1, "2026-08-01", "Mortgage", "seen id"),
                (3, "2026-08-01", "Mortgage", HOME.upper() + " XXXX 123"),
                (4, "2026-08-01", "Brand new product", "unmapped text"),
                (5, "2026-08-01", "Mortgage", " "),
                (6, "2026-08-01", "Prepaid card", "new card text"),
                (7, "2026-08-02", "Prepaid card", "New card text!")]
        chosen, excluded = select_unseen(archive(rows), self.seen)
        self.assertEqual(list(chosen["complaint_id"]), [6])
        self.assertEqual(list(chosen["label"]), ["Credit card"])
        self.assertEqual(excluded, {"no_narrative": 1, "already_tracked": 1, "repeats_tracked_text": 1,
                                    "repeats_within_archive": 1, "unmapped_products": {"Brand new product": 1}})

    def test_reads_zip_and_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "export.zip"
            for frame, valid in ((archive([(9, "2026-08-01", "Mortgage", "text")]), True),
                                 (pd.DataFrame({"Complaint ID": [9]}), False)):
                with zipfile.ZipFile(path, "w") as handle:
                    handle.writestr("export.csv", frame.to_csv(index=False))
                if valid:
                    self.assertEqual(len(read_archive(path)), 1)
                else:
                    with self.assertRaisesRegex(ValueError, "Consumer complaint narrative"):
                        read_archive(path)

    def test_evaluation_applies_the_service_review_rules(self):
        pipeline = make_pipeline(TfidfVectorizer(), LogisticRegression(C=1000))
        pipeline.fit([HOME, CARD], ["Mortgage", "Credit card"])
        rows = [(3, "2026-08-01", "Mortgage", HOME + " again"), (4, "2026-08-03", "Credit card", CARD + " again"),
                (5, "2026-08-02", "Credit card", "mortgage")]
        result = evaluate(archive(rows), self.seen, pipeline)
        self.assertEqual((result["rows"], result["date_range"]), (3, ["2026-08-01", "2026-08-03"]))
        self.assertEqual(result["accuracy"], 0.6667)
        self.assertEqual(result["review"]["accepted_accuracy"], 1.0)
        self.assertEqual(result["review"]["errors_caught"], 1.0)

    def test_macro_f1_covers_only_classes_in_the_archive(self):
        pipeline = make_pipeline(TfidfVectorizer(), LogisticRegression(C=1000))
        pipeline.fit([HOME, CARD], ["Mortgage", "Credit card"])
        rows = [(3, "2026-08-01", "Mortgage", HOME + " again"), (4, "2026-08-01", "Mortgage", CARD + " again")]
        result = evaluate(archive(rows), self.seen, pipeline)
        self.assertEqual((result["macro_f1"], result["classes_absent"]), (0.6667, ["Credit card"]))

    def test_nothing_unseen_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "No unseen"):
            evaluate(archive([(1, "2026-08-01", "Mortgage", "x")]), self.seen, None)


if __name__ == "__main__":
    unittest.main()
