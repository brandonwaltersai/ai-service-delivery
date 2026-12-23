"""Complaint triage API. This is a routing aid, not an automated decision system."""
import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import joblib
from sklearn.utils.validation import check_is_fitted
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("TRIAGE_MODEL_PATH", ROOT / "models" / "triage_model.joblib"))
METRICS_PATH = Path(os.environ.get("TRIAGE_METRICS_PATH", ROOT / "docs" / "eval_metrics.json"))
LOW_CONFIDENCE_THRESHOLD = 0.35
MAX_TEXT_LENGTH = 20_000
logger = logging.getLogger(__name__)
app = FastAPI(title="Complaint Triage Service", version="1.1.0")

@lru_cache(maxsize=1)
def get_model():
    # Only load locally produced/trusted artifacts. joblib is not safe for untrusted uploads.
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or not hasattr(bundle.get("pipeline"), "predict_proba"):
        raise ValueError("Invalid model artifact")
    pipeline = bundle['pipeline']
    check_is_fitted(pipeline)
    if len(pipeline.classes_) < 2:
        raise ValueError('Invalid classifier labels')
    return bundle

def require_model():
    try:
        return get_model()
    except Exception as exc:
        # Do not log input narratives or internal exception details to the client.
        logger.warning("Model unavailable (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Model unavailable") from exc

class PredictRequest(BaseModel):
    narrative: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)
    top_k: int = Field(default=3, ge=1, le=9)

    @field_validator("narrative")
    @classmethod
    def reject_blank(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("narrative must not be blank")
        return value

class RankedLabel(BaseModel):
    label: str
    confidence: float

class PredictResponse(BaseModel):
    predicted_label: str
    confidence: float
    top_k: List[RankedLabel]
    low_confidence: bool

@app.get("/health")
def health():
    """Backward-compatible liveness endpoint; readiness is a separate check."""
    return {"status": "ok", "model_loaded": get_model.cache_info().currsize > 0,
            "model_artifact_present": MODEL_PATH.is_file()}

@app.get("/ready")
def ready():
    require_model()
    return {"status": "ready"}

@app.get("/metrics")
def metrics() -> Dict:
    """Stored evaluation metrics, not runtime telemetry."""
    try:
        return json.loads(METRICS_PATH.read_text())
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Evaluation metrics unavailable") from exc

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    pipeline = require_model()["pipeline"]
    try:
        proba = pipeline.predict_proba([req.narrative])[0]
        ranked = sorted(zip(pipeline.classes_, proba), key=lambda x: x[1], reverse=True)
        predicted_label, confidence = ranked[0]
        return PredictResponse(
            predicted_label=str(predicted_label),
            confidence=round(float(confidence), 4),
            top_k=[RankedLabel(label=str(label), confidence=round(float(prob), 4))
                   for label, prob in ranked[:req.top_k]],
            low_confidence=bool(confidence < LOW_CONFIDENCE_THRESHOLD),
        )
    except Exception as exc:
        logger.error("Inference failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Inference unavailable") from exc
