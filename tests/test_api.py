import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from scripts.smoke_service import MACRO_F1_FLOOR
from src.app import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_artifact_present"] is True
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"


def test_predict_mortgage():
    r = client.post("/predict", json={
        "narrative": "My mortgage servicer is refusing to apply my monthly payment correctly and is threatening foreclosure."
    })
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_label"] == "Mortgage"
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["top_k"]) == 3


def test_predict_credit_reporting():
    r = client.post("/predict", json={
        "narrative": "There is incorrect information on my credit report that does not belong to me and the bureau won't remove it."
    })
    assert r.status_code == 200
    assert r.json()["predicted_label"] == "Credit reporting"


def test_predict_returns_low_confidence_flag():
    r = client.post("/predict", json={"narrative": "hello"})
    assert r.status_code == 200
    assert "low_confidence" in r.json()


def test_metrics_endpoint():
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["n_classes"] == 9
    assert body["model_macro_f1"] > body["baseline_macro_f1"]
    # Bounded regression floor, not a production accuracy guarantee.
    assert body["model_macro_f1"] >= MACRO_F1_FLOOR
    assert body["model_id"] == client.get("/ready").json()["model_id"]
    prediction = client.post("/predict", json={"narrative": "home mortgage"})
    assert prediction.json()["model_id"] == body["model_id"]
