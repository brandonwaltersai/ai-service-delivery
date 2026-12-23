"""Train a complaint-triage classifier: narrative text -> product category.

Baseline: TF-IDF + multinomial logistic regression. Chosen over
a transformer for this baseline deliberately: sub-second inference on CPU,
no GPU/hosting dependency, and — for a compliance-adjacent workflow like
support triage — a coefficient-inspectable model is easier to audit than a
fine-tuned LLM. See docs/results.md for the tradeoff discussion.
"""
import hashlib
import io
import json
import os
from pathlib import Path

import sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier

from src.artifacts import SCHEMA_VERSION, write_artifact

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.environ.get("TRIAGE_DATA_PATH", ROOT / "data" / "complaints_2026.csv.xz"))
MODEL_PATH = Path(os.environ.get("TRIAGE_MODEL_PATH", ROOT / "models" / "triage_model.joblib"))
METRICS_PATH = Path(os.environ.get("TRIAGE_METRICS_PATH", ROOT / "docs" / "eval_metrics.json"))

RANDOM_SEED = 42
# Selected on May 2026 complaints; see docs/retraining_2026.md.
REGULARIZATION_C = 10


def train():
    if MODEL_PATH.resolve() == METRICS_PATH.resolve():
        raise ValueError("Model and metrics paths must be distinct")
    # Fingerprint the exact bytes used by pandas, not a later reread.
    data = DATA_PATH.read_bytes()
    df = pd.read_csv(io.BytesIO(data), compression="xz" if DATA_PATH.suffix == ".xz" else None)
    X, y = df["narrative"], df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )

    baseline = DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED)
    baseline.fit(X_train, y_train)
    baseline_f1 = f1_score(y_test, baseline.predict(X_test), average="macro")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, stop_words="english")),
        ("clf", LogisticRegression(C=REGULARIZATION_C, max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    macro_f1 = f1_score(y_test, preds, average="macro")
    weighted_f1 = f1_score(y_test, preds, average="weighted")
    report = classification_report(y_test, preds, output_dict=True)
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, preds, labels=labels).tolist()

    metrics = {
        "n_train": len(X_train), "n_test": len(X_test), "n_classes": len(labels),
        "baseline_macro_f1": round(baseline_f1, 4),
        "model_macro_f1": round(macro_f1, 4),
        "model_weighted_f1": round(weighted_f1, 4),
        "per_class": {k: {"precision": round(v["precision"], 3), "recall": round(v["recall"], 3),
                           "f1": round(v["f1-score"], 3), "support": int(v["support"])}
                      for k, v in report.items() if k in labels},
        "confusion_matrix": {"labels": labels, "matrix": cm},
    }
    model_id = write_artifact(MODEL_PATH, {
        "schema_version": SCHEMA_VERSION, "pipeline": pipeline, "labels": labels,
        "metrics": metrics, "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "sklearn_version": sklearn.__version__, "random_seed": RANDOM_SEED,
    })
    metrics["model_id"] = model_id
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print(f"Baseline (majority-class) macro F1: {baseline_f1:.3f}")
    print(f"Model macro F1: {macro_f1:.3f}  |  weighted F1: {weighted_f1:.3f}")
    print(f"Model ID (SHA-256): {model_id}")
    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    train()
