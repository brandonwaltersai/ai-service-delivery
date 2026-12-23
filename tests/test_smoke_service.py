"""Regression for the observed container startup connection reset."""
import unittest
from unittest.mock import patch

from scripts.smoke_service import smoke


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
