"""Test the released classifier on complaints it has never seen; trains nothing.

Input is a CFPB narratives archive ZIP or CSV. Criteria are the ones already
fixed in assess_reliability. Excluded rows are counted, never dropped silently.
Usage: python -m scripts.evaluate_archive ARCHIVE [ARCHIVE ...] [--out result.json]
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from scripts.assess_reliability import CRITERIA, ece, normalize, reviewable, selective
from src.app import LOW_CONFIDENCE_THRESHOLD, MODEL_PATH
from src.artifacts import load_artifact
from src.data_prep import PRODUCT_MAP
from src.train import DATA_PATH

COLUMNS = {"Complaint ID": "complaint_id", "Date received": "received", "Product": "product",
           "Consumer complaint narrative": "narrative"}
TRACKED = ("complaints_clean.csv", "complaints_2026.csv.xz")


def read_archive(path):
    """Read one export, failing loudly when an expected column is absent."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [name for name in COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"{path} lacks columns {missing}; found {list(frame.columns)}")
    return frame[list(COLUMNS)]


def screen(archive, seen):
    """Keep narratives absent from the tracked dataset, labeled or not; count the rest."""
    rows = archive.rename(columns=COLUMNS)
    rows = rows.assign(complaint_id=pd.to_numeric(rows["complaint_id"]),
                       label=rows["product"].map(PRODUCT_MAP), key=normalize(rows["narrative"]))
    excluded = {}

    def drop(name, mask):
        nonlocal rows
        excluded[name] = int(mask.sum())
        rows = rows[~mask]

    drop("no_narrative", rows["narrative"].str.strip() == "")
    drop("already_tracked", rows["complaint_id"].isin(seen["complaint_id"]))
    drop("repeats_tracked_text", rows["key"].isin(normalize(seen["narrative"])))
    drop("repeats_within_archive", rows["key"].duplicated())
    return rows, excluded


def select_unseen(archive, seen):
    """Keep labeled narratives absent from the tracked dataset; count the rest."""
    rows, excluded = screen(archive, seen)
    unmapped = rows["label"].isna()
    excluded["unmapped_products"] = {k: int(v) for k, v in rows.loc[unmapped, "product"].value_counts().items()}
    return rows[~unmapped], excluded


def evaluate(archive, seen, pipeline):
    """Score unseen complaints at their natural mix and at the tracked class mix."""
    rows, excluded = select_unseen(archive, seen)
    if rows.empty:
        raise ValueError(f"No unseen labeled complaints; excluded {excluded}")
    proba = pipeline.predict_proba(rows["narrative"])
    y, pred, conf = rows["label"].to_numpy(), pipeline.classes_[proba.argmax(1)], proba.max(1)
    correct = pred == y
    gated = reviewable(pipeline, rows["narrative"], conf)
    review = selective(gated, correct, LOW_CONFIDENCE_THRESHOLD)
    accepted = gated >= LOW_CONFIDENCE_THRESHOLD
    share, natural = seen["label"].value_counts(normalize=True), rows["label"].value_counts(normalize=True)
    weight = (share.reindex(natural.index) / natural).loc[y].to_numpy()
    present = sorted(set(y))
    f1s = f1_score(y, pred, average=None, labels=present, zero_division=0)
    received = pd.to_datetime(rows["received"], format="mixed")
    result = {
        "rows": len(rows), "date_range": [str(received.min().date()), str(received.max().date())],
        "excluded": excluded, "macro_f1": round(float(np.mean(f1s)), 4), "accuracy": round(float(correct.mean()), 4),
        "ece": round(ece(conf, correct), 4), "review": review,
        "accepted_accuracy_at_tracked_mix": round(float(np.average(correct[accepted], weights=weight[accepted])), 4)
        if accepted.any() else None,
        "per_class": {c: {"f1": round(float(f), 4), "support": int((y == c).sum())} for c, f in zip(present, f1s)},
        "classes_absent": sorted(set(pipeline.classes_) - set(present))}
    result["checks"] = {
        "macro_f1": result["macro_f1"] >= CRITERIA["later_id_macro_f1_min"],
        "accepted_accuracy": (review["accepted_accuracy"] or 0) >= CRITERIA["accepted_accuracy_min"],
        "calibration": result["ece"] <= CRITERIA["ece_max"],
        "class_level": bool(min(f1s) >= CRITERIA["class_f1_min"])}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+")
    parser.add_argument("--out")
    args = parser.parse_args()
    bundle = load_artifact(MODEL_PATH)
    combined = pd.concat([read_archive(path) for path in args.archives], ignore_index=True)
    tracked = pd.concat([pd.read_csv(DATA_PATH.with_name(name)) for name in TRACKED], ignore_index=True)
    outcome = {"model_id": bundle["model_id"], **evaluate(combined, tracked, bundle["pipeline"])}
    text = json.dumps(outcome, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text + "\n")
