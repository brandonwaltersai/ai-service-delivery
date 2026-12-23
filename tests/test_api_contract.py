"""Offline contract tests with a tiny synthetic classifier, no complaint data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import sklearn
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from src import app as service
from src.artifacts import SCHEMA_VERSION, write_artifact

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
        bundle = {
            "schema_version": SCHEMA_VERSION, "pipeline": pipeline,
            "labels": list(pipeline.classes_), "sklearn_version": sklearn.__version__,
            "dataset_sha256": "a" * 64, "random_seed": 42,
            "metrics": {"n_classes": 2, "baseline_macro_f1": 0.33,
                        "model_macro_f1": 0.75, "model_weighted_f1": 0.75},
        }
        return write_artifact(self.path, bundle)
    def test_liveness_and_missing_artifact(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/ready").status_code, 503)
        self.assertEqual(self.client.get("/metrics").status_code, 503)
        self.assertEqual(self.client.post("/predict", json={"narrative":"home loan"}).status_code, 503)
    def test_invalid_requests(self):
        for payload in [{"narrative":" "}, {"narrative":""}, {"narrative":"x"*20001}, {"narrative":"ok","top_k":0}, {"narrative":"ok","top_k":10}]:
            self.assertEqual(self.client.post("/predict", json=payload).status_code, 422)
    def test_ready_and_predict(self):
        model_id = self.train_fixture()
        ready = self.client.get("/ready")
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(ready.json()["model_id"], model_id)
        response = self.client.post("/predict", json={"narrative":"mortgage home", "top_k":1})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["predicted_label"], "Mortgage")
        self.assertEqual(len(response.json()["top_k"]), 1)
        self.assertEqual(response.json()["model_id"], model_id)
        metrics = self.client.get("/metrics")
        self.assertEqual(metrics.status_code, 200)
        self.assertEqual(metrics.json()["model_id"], model_id)
        self.assertEqual(metrics.json()["n_classes"], 2)
    def test_low_confidence_boundary(self):
        self.train_fixture()
        for confidence, flagged in ((0.7099, True), (0.71, False)):
            with patch.object(service, "probabilities", return_value=[confidence, 1 - confidence]):
                body = self.client.post("/predict", json={"narrative": "home loan card fraud charge"}).json()
            self.assertEqual((body["confidence"], body["low_confidence"]), (confidence, flagged))
    def test_few_known_words_go_to_review_despite_confidence(self):
        self.train_fixture()
        # Repeats and unknown words do not count towards the minimum of five.
        for text, known, flagged in (("home loan card fraud fraud zzqx", 4, True),
                                     ("home loan card fraud charge", 5, False)):
            with patch.object(service, "probabilities", return_value=[0.99, 0.01]):
                body = self.client.post("/predict", json={"narrative": text}).json()
            self.assertEqual((body["known_words"], body["low_confidence"]), (known, flagged))
    def test_corrupt_artifact_not_ready(self):
        self.path.write_bytes(b"invalid artifact")
        self.assertEqual(self.client.get("/ready").status_code, 503)

    def test_unfitted_artifact_is_not_ready(self):
        self.train_fixture()
        bundle = joblib.load(self.path)
        bundle["pipeline"] = make_pipeline(TfidfVectorizer(), LogisticRegression())
        joblib.dump(bundle, self.path)
        self.assertEqual(self.client.get("/ready").status_code, 503)
        self.assertEqual(self.client.get("/metrics").status_code, 503)

    def test_label_metric_mismatch_is_not_ready(self):
        self.train_fixture()
        bundle = joblib.load(self.path)
        bundle["metrics"]["n_classes"] = 99
        joblib.dump(bundle, self.path)
        self.assertEqual(self.client.get("/ready").status_code, 503)

    def test_runtime_version_mismatch_is_not_ready(self):
        self.train_fixture()
        bundle = joblib.load(self.path)
        bundle["sklearn_version"] = "0.0"
        joblib.dump(bundle, self.path)
        self.assertEqual(self.client.get("/ready").status_code, 503)

    def test_legacy_artifact_requires_retrain(self):
        self.train_fixture()
        bundle = joblib.load(self.path)
        joblib.dump({"pipeline": bundle["pipeline"]}, self.path)
        self.assertEqual(self.client.get("/ready").status_code, 503)

    def test_atomic_replacement_failed_validation_keeps_artifact(self):
        model_id = self.train_fixture()
        bundle = joblib.load(self.path)
        bundle["metrics"]["n_classes"] = 99
        with self.assertRaises(ValueError):
            write_artifact(self.path, bundle)
        self.assertEqual(self.client.get("/ready").json()["model_id"], model_id)

    def test_version_switch_requires_restart_and_can_roll_back(self):
        old_id = self.train_fixture()
        old_bytes = self.path.read_bytes()
        self.assertEqual(self.client.get("/ready").json()["model_id"], old_id)
        bundle = joblib.load(self.path)
        bundle["dataset_sha256"] = "b" * 64
        bundle["metrics"]["model_macro_f1"] = 0.8
        new_id = write_artifact(self.path, bundle)
        self.assertNotEqual(new_id, old_id)
        self.assertEqual(self.client.get("/metrics").json()["model_id"], old_id)
        self.assertEqual(self.client.get("/metrics").json()["model_macro_f1"], 0.75)
        service.get_model.cache_clear()  # simulate a new process
        self.assertEqual(self.client.get("/ready").json()["model_id"], new_id)
        self.assertEqual(self.client.get("/metrics").json()["model_macro_f1"], 0.8)
        self.path.write_bytes(old_bytes)
        service.get_model.cache_clear()
        self.assertEqual(self.client.get("/ready").json()["model_id"], old_id)

if __name__ == "__main__":
    unittest.main()
