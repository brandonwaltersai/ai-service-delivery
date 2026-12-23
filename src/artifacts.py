"""Versioned, trusted local model artifacts; no registry or hot reload."""
import hashlib
import io
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import sklearn

SCHEMA_VERSION = 1


def probabilities(pipeline, narrative):
    values = np.asarray(pipeline.predict_proba([narrative]), dtype=float)
    if (values.shape != (1, len(pipeline.classes_)) or
            not np.isfinite(values).all() or
            (values < 0).any() or (values > 1).any() or
            not np.isclose(values.sum(), 1.0)):
        raise ValueError("Invalid model probabilities")
    return values[0]


def known_words(pipeline, narrative):
    """Count distinct non-stop words of the narrative in the model vocabulary."""
    vectorizer = pipeline[0]
    return len({term for term in vectorizer.build_analyzer()(narrative)
                if " " not in term and term in vectorizer.vocabulary_})


def validate_bundle(bundle):
    if not isinstance(bundle, dict) or bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported model artifact schema; retrain")
    if bundle.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Model and runtime scikit-learn versions differ")
    pipeline = bundle["pipeline"]
    labels = bundle["labels"]
    if (not isinstance(labels, list) or not 2 <= len(labels) <= 9 or
            not all(isinstance(label, str) and label for label in labels) or
            len(set(labels)) != len(labels) or list(pipeline.classes_) != labels):
        raise ValueError("Invalid model labels")
    metrics = bundle["metrics"]
    if not isinstance(metrics, dict) or metrics.get("n_classes") != len(labels):
        raise ValueError("Model and metrics class counts differ")
    for key in ("baseline_macro_f1", "model_macro_f1", "model_weighted_f1"):
        if (not isinstance(metrics.get(key), (int, float)) or
                not 0 <= metrics[key] <= 1):
            raise ValueError("Invalid evaluation metric")
    digest = bundle["dataset_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Missing dataset fingerprint")
    probabilities(pipeline, "model readiness probe")
    return bundle


def load_artifact(path):
    # A hash identifies exact bytes; it is NOT a signature or a trust check.
    # joblib deserialization is executable: use only operator-built artifacts.
    data = Path(path).read_bytes()
    bundle = validate_bundle(joblib.load(io.BytesIO(data)))
    return {**bundle, "model_id": hashlib.sha256(data).hexdigest()}


def write_artifact(path, bundle):
    validate_bundle(bundle)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same filesystem, complete file before replacement; failed writes leave
    # the previous artifact intact. No in-process hot reload is supported.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            joblib.dump(bundle, handle, compress=3)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        model_id = hashlib.sha256(temporary.read_bytes()).hexdigest()
        os.replace(temporary, path)
        return model_id
    finally:
        temporary.unlink(missing_ok=True)
