"""Train a complaint-triage classifier: narrative text -> product category.

Baseline: TF-IDF + multinomial logistic regression (one-vs-rest). Chosen over
a transformer for this baseline deliberately: sub-second inference on CPU,
no GPU/hosting dependency, and — for a compliance-adjacent workflow like
support triage — a coefficient-inspectable model is easier to audit than a
fine-tuned LLM. See docs/results.md for the tradeoff discussion.
"""
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.environ.get("TRIAGE_DATA_PATH", ROOT / "data" / "complaints_clean.csv"))
MODEL_PATH = Path(os.environ.get("TRIAGE_MODEL_PATH", ROOT / "models" / "triage_model.joblib"))
METRICS_PATH = Path(os.environ.get("TRIAGE_METRICS_PATH", ROOT / "docs" / "eval_metrics.json"))
MODEL_DIR = MODEL_PATH.parent

RANDOM_SEED = 42


def train():
    df = pd.read_csv(DATA_PATH)
    X, y = df["narrative"], df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )

    baseline = DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED)
    baseline.fit(X_train, y_train)
    baseline_f1 = f1_score(y_test, baseline.predict(X_test), average="macro")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    macro_f1 = f1_score(y_test, preds, average="macro")
    weighted_f1 = f1_score(y_test, preds, average="weighted")
    report = classification_report(y_test, preds, output_dict=True)
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, preds, labels=labels).tolist()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "labels": labels}, MODEL_PATH)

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
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print(f"Baseline (majority-class) macro F1: {baseline_f1:.3f}")
    print(f"Model macro F1: {macro_f1:.3f}  |  weighted F1: {weighted_f1:.3f}")
    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    train()
