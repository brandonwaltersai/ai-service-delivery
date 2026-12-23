"""Smoke-check regressions: startup connection reset and release quality gate."""
import unittest
from unittest.mock import patch

from scripts.smoke_service import MACRO_F1_FLOOR, smoke


class SmokeStartupTests(unittest.TestCase):
    @patch("scripts.smoke_service.time.sleep")
    @patch("scripts.smoke_service.request")
    def test_retry_connection_reset_during_startup(self, request, sleep):
        request.side_effect = [
            ConnectionResetError("startup"), (200, {}),
            (503, {}), (503, {}), (503, {}),
        ]
        smoke("http://127.0.0.1:8000", unavailable=True)
        self.assertEqual(sleep.call_count, 1)
        self.assertEqual(request.call_count, 5)

    @patch("scripts.smoke_service.time.sleep")
    @patch("scripts.smoke_service.request", side_effect=ConnectionResetError("startup"))
    def test_startup_retry_is_bounded(self, request, sleep):
        with self.assertRaisesRegex(RuntimeError, "30 attempts"):
            smoke("http://127.0.0.1:8000", unavailable=True)
        self.assertEqual(request.call_count, 30)


class SmokeQualityGateTests(unittest.TestCase):
    def run_smoke(self, macro_f1):
        def respond(base, path, payload=None):
            if path == "/ready":
                return 200, {"model_id": "m"}
            if path == "/metrics":
                return 200, {"model_id": "m", "n_classes": 9, "baseline_macro_f1": 0.0422,
                             "model_macro_f1": macro_f1, "dataset_sha256": "a" * 64,
                             "sklearn_version": "test"}
            if path == "/predict":
                if not payload["narrative"].strip():
                    return 422, {}
                label = "Mortgage" if "mortgage" in payload["narrative"] else "Credit reporting"
                return 200, {"predicted_label": label, "model_id": "m", "top_k": [1, 2, 3]}
            return 200, {}
        with patch("scripts.smoke_service.request", side_effect=respond):
            smoke("http://127.0.0.1:8000", requests=2)

    def test_rejects_candidate_below_floor(self):
        # Beats the majority baseline and answers both examples, but is degraded.
        with self.assertRaisesRegex(RuntimeError, "Release gate failed"):
            self.run_smoke(MACRO_F1_FLOOR - 0.0001)

    def test_accepts_candidate_at_floor(self):
        self.run_smoke(MACRO_F1_FLOOR)
