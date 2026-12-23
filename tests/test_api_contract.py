"""Offline contract tests with a tiny synthetic classifier, no complaint data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from src import app as service

class APIContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "model.joblib"
        self.patcher = patch.object(service, "MODEL_PATH", self.path)
        self.patcher.start()
        service.get_model.cache_clear()
        self.client = TestClient(service.app)
    def tearDown(self):
        service.get_model.cache_clear()
        self.patcher.stop()
        self.tmp.cleanup()
    def train_fixture(self):
        pipeline = make_pipeline(TfidfVectorizer(), LogisticRegression())
        pipeline.fit(["mortgage home payment", "mortgage loan home", "card fraud charge", "credit card charge"], ["Mortgage", "Mortgage", "Credit card", "Credit card"])
        joblib.dump({"pipeline": pipeline}, self.path)
    def test_liveness_and_missing_artifact(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/ready").status_code, 503)
        self.assertEqual(self.client.post("/predict", json={"narrative":"home loan"}).status_code, 503)
    def test_invalid_requests(self):
        for payload in [{"narrative":" "}, {"narrative":""}, {"narrative":"x"*20001}, {"narrative":"ok","top_k":0}, {"narrative":"ok","top_k":10}]:
            self.assertEqual(self.client.post("/predict", json=payload).status_code, 422)
    def test_ready_and_predict(self):
        self.train_fixture()
        self.assertEqual(self.client.get("/ready").status_code, 200)
        response = self.client.post("/predict", json={"narrative":"mortgage home", "top_k":1})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["predicted_label"], "Mortgage")
        self.assertEqual(len(response.json()["top_k"]), 1)
    def test_unfitted_artifact_not_ready(self):
        pipeline = make_pipeline(TfidfVectorizer(), LogisticRegression())
        joblib.dump({"pipeline": pipeline}, self.path)
        self.assertEqual(self.client.get("/ready").status_code, 503)

    def test_corrupt_artifact_not_ready(self):
        self.path.write_bytes(b"invalid artifact")
        self.assertEqual(self.client.get("/ready").status_code, 503)

if __name__ == "__main__":
    unittest.main()
