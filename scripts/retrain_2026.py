"""Reproduce the 2026 retraining study; replaces no served model.

Follows docs/retraining_2026.md: choose on the last training month, refit, then
compare with the released model on a later archive. The recorded comparison was
run at commit 349c1af, when the released model was the original one.
Usage: python -m scripts.retrain_2026 --train JAN_FEB MAR APR MAY --test JUNE [--out result.json]
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from scripts.assess_reliability import CRITERIA, ece, model, normalize, reviewable, selective, threshold_for_accuracy
from scripts.build_dataset import ORIGINAL_PATH
from scripts.evaluate_archive import read_archive, select_unseen
from src.app import LOW_CONFIDENCE_THRESHOLD, MODEL_PATH
from src.artifacts import load_artifact
from src.train import RANDOM_SEED

CLASS_CAP = 3000
C_VALUES = (1, 3, 10)
MACRO_F1_TOLERANCE = 0.005
FIELDS = ["complaint_id", "label", "narrative", "key"]


def choose(candidates):
    """Near-best macro F1, then the smallest dataset, then the lowest ECE."""
    best = max(c["macro_f1"] for c in candidates)
    near = [c for c in candidates if c["macro_f1"] >= best - MACRO_F1_TOLERANCE]
    return min(near, key=lambda c: (c["rows"], c["ece"]))


def cap(frame):
    """Limit each class to CLASS_CAP rows."""
    return pd.concat([group.sample(min(len(group), CLASS_CAP), random_state=RANDOM_SEED)
                      for _, group in frame.groupby("label")])


def score(pipeline, rows, threshold):
    """Return the reported measures, the predictions and the accepted mask."""
    proba = pipeline.predict_proba(rows["narrative"])
    y, pred, conf = rows["label"].to_numpy(), pipeline.classes_[proba.argmax(1)], proba.max(1)
    f1s = f1_score(y, pred, average=None, labels=pipeline.classes_)
    gated = reviewable(pipeline, rows["narrative"], conf)
    result = {"macro_f1": round(float(f1s.mean()), 4), "accuracy": round(float((pred == y).mean()), 4),
              "ece": round(ece(conf, pred == y), 4), "review": selective(gated, pred == y, threshold),
              "accepted_errors": int(((gated >= threshold) & (pred != y)).sum()),
              "per_class_f1": {c: round(float(f), 4) for c, f in zip(pipeline.classes_, f1s)}}
    return result, pred, gated >= threshold


def compare_on_validation(tracked, months):
    """Score every candidate on the last month, trained on what came before."""
    earlier = pd.concat(months[:-1]).drop_duplicates("key")
    combined = pd.concat([tracked, earlier])
    held = months[-1][~months[-1]["key"].isin(combined["key"])]
    results = []
    for name, frame in (("tracked", tracked), ("tracked_plus_2026_capped", cap(combined)),
                        ("tracked_plus_2026", combined), ("2026_only", earlier)):
        vectorizer = model().named_steps["tfidf"]
        features, target = vectorizer.fit_transform(frame["narrative"]), vectorizer.transform(held["narrative"])
        for c in C_VALUES:
            classifier = LogisticRegression(**{**model().named_steps["clf"].get_params(), "C": c})
            proba = classifier.fit(features, frame["label"]).predict_proba(target)
            pred = classifier.classes_[proba.argmax(1)]
            results.append({"data": name, "rows": len(frame), "C": c,
                            "macro_f1": round(float(f1_score(held["label"], pred, average="macro")), 4),
                            "ece": round(ece(proba.max(1), pred == held["label"].to_numpy()), 4)})
    return results, len(held)


def intervals(y, old, new, accepted):
    """Bootstrap 95% intervals, resampling both models on the same rows."""
    rng, gains, scores, accuracy = np.random.default_rng(RANDOM_SEED), [], [], []
    labels = sorted(set(y))
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        scores.append(f1_score(y[i], new[i], average="macro", labels=labels))
        gains.append(scores[-1] - f1_score(y[i], old[i], average="macro", labels=labels))
        accuracy.append((new[i] == y[i])[accepted[i]].mean())
    return {name: [round(float(q), 4) for q in np.percentile(values, [2.5, 97.5])]
            for name, values in (("macro_f1_gain", gains), ("macro_f1", scores), ("accepted_accuracy", accuracy))}


def study(train_paths, test_path):
    """Run selection, refit and the single later-month comparison."""
    tracked = pd.read_csv(ORIGINAL_PATH)
    tracked = tracked.assign(key=normalize(tracked["narrative"]))[FIELDS]
    months = [select_unseen(read_archive(path), tracked)[0][FIELDS] for path in train_paths]
    candidates, validation_rows = compare_on_validation(tracked, months)
    chosen = choose(candidates)
    recent = pd.concat(months).drop_duplicates("key")
    combined = pd.concat([tracked, recent])
    rows = {"tracked": tracked, "tracked_plus_2026_capped": cap(combined), "tracked_plus_2026": combined,
            "2026_only": recent}[chosen["data"]].reset_index(drop=True)
    candidate = model().set_params(clf__C=chosen["C"])
    folds = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)
    proba = cross_val_predict(candidate, rows["narrative"], rows["label"], cv=folds, method="predict_proba", n_jobs=2)
    right = np.array(sorted(rows["label"].unique()))[proba.argmax(1)] == rows["label"].to_numpy()
    raw = threshold_for_accuracy(proba.max(1), right, CRITERIA["accepted_accuracy_min"])
    if raw is None:
        raise ValueError("No threshold reaches the accepted accuracy target")
    threshold = float(np.ceil(raw * 100) / 100)
    candidate.fit(rows["narrative"], rows["label"])
    test, excluded = select_unseen(read_archive(test_path), combined)
    released = load_artifact(MODEL_PATH)
    old, old_pred, _ = score(released["pipeline"], test, LOW_CONFIDENCE_THRESHOLD)
    new, new_pred, accepted = score(candidate, test, threshold)
    return {"candidates": candidates, "validation_rows": validation_rows, "chosen": chosen,
            "training_rows": len(rows), "threshold": threshold, "test_rows": len(test), "test_excluded": excluded,
            "current": old, "new": new,
            "intervals_95": intervals(test["label"].to_numpy(), old_pred, new_pred, accepted)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--out")
    args = parser.parse_args()
    if len(args.train) < 2:
        parser.error("--train needs at least two archives, in date order")
    text = json.dumps(study(args.train, args.test), indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text + "\n")
