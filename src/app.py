"""Complaint triage service — classifies incoming complaint text into a routing category."""
import json
from pathlib import Path
from typing import Dict, List

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "triage_model.joblib"
METRICS_PATH = Path(__file__).resolve().parents[1] / "docs" / "eval_metrics.json"

app = FastAPI(title="Complaint Triage Service", version="1.0.0")

_bundle = None


def get_model():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise RuntimeError("Model not trained yet. Run: python -m src.train")
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class PredictRequest(BaseModel):
    narrative: str
    top_k: int = 3


class RankedLabel(BaseModel):
    label: str
    confidence: float


class PredictResponse(BaseModel):
    predicted_label: str
    confidence: float
    top_k: List[RankedLabel]
    low_confidence: bool


LOW_CONFIDENCE_THRESHOLD = 0.35


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/metrics")
def metrics() -> Dict:
    if not METRICS_PATH.exists():
        return {"error": "no metrics yet — run python -m src.train"}
    return json.loads(METRICS_PATH.read_text())


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    bundle = get_model()
    pipeline, labels = bundle["pipeline"], bundle["labels"]

    proba = pipeline.predict_proba([req.narrative])[0]
    ranked = sorted(zip(pipeline.classes_, proba), key=lambda x: x[1], reverse=True)
    top = ranked[: max(1, req.top_k)]

    predicted_label, confidence = ranked[0]
    return PredictResponse(
        predicted_label=predicted_label,
        confidence=round(float(confidence), 4),
        top_k=[RankedLabel(label=l, confidence=round(float(c), 4)) for l, c in top],
        low_confidence=bool(confidence < LOW_CONFIDENCE_THRESHOLD),
    )
