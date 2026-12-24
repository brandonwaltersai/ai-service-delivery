"""Check whether complaints in a product the model does not cover go to review.

Trains and changes nothing. Protocol: docs/uncovered_category.md.
Usage: python -m scripts.evaluate_uncovered ARCHIVE [ARCHIVE ...] [--out result.json]
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from scipy.stats import beta

from scripts.assess_reliability import CRITERIA, reviewable
from scripts.evaluate_archive import TRACKED, read_archive, screen
from src.app import LOW_CONFIDENCE_THRESHOLD, MODEL_PATH
from src.artifacts import load_artifact
from src.train import DATA_PATH

PRODUCT = "Debt or credit management"


def outcome(flagged, n):
    """Rate, one-sided 95% exact lower bound, and the result against the existing mark."""
    mark = CRITERIA["unknown_category_flagged_min"]
    lower = float(beta.ppf(0.05, flagged, n - flagged + 1)) if flagged else 0.0
    verdict = "Pass" if lower >= mark else "Inconclusive" if flagged / n >= mark else "Fail"
    return {"flagged_rate": round(flagged / n, 4), "lower_bound_95": round(lower, 4), "outcome": verdict}


def evaluate(archives, seen, pipeline, gate=reviewable):
    """Score every uncovered complaint once; repeats across archives count once."""
    kept, excluded = [], {}
    for name, archive in archives.items():
        product = archive[archive["Product"] == PRODUCT]
        rows, excluded[name] = screen(product, seen)
        kept.append(rows.assign(archive=name))
    rows = pd.concat(kept)
    repeated = rows["key"].duplicated()
    rows = rows[~repeated]
    proba = pipeline.predict_proba(rows["narrative"])
    conf, routed = proba.max(1), pd.Series(pipeline.classes_[proba.argmax(1)])
    accepted = gate(pipeline, rows["narrative"], conf) >= LOW_CONFIDENCE_THRESHOLD
    by_archive = pd.Series(~accepted).groupby(rows["archive"].to_numpy(), sort=False).agg(["size", "sum"])
    return {"product": PRODUCT, "n": len(rows), "flagged": int((~accepted).sum()),
            **outcome(int((~accepted).sum()), len(rows)),
            "accepted_at_or_above_0.90": int((accepted & (conf >= .9)).sum()),
            "accepted_as": {k: int(v) for k, v in routed[accepted].value_counts().items()},
            "by_archive": {k: {"n": int(r["size"]), "flagged": int(r["sum"])} for k, r in by_archive.iterrows()},
            "excluded": excluded, "repeats_across_archives": int(repeated.sum())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    bundle = load_artifact(MODEL_PATH)
    tracked = pd.concat([pd.read_csv(DATA_PATH.with_name(name)) for name in TRACKED], ignore_index=True)
    result = {"model_id": bundle["model_id"],
              "archives": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.archives},
              **evaluate({p.name: read_archive(p) for p in args.archives}, tracked, bundle["pipeline"])}
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
