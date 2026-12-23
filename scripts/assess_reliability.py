"""Bounded reliability assessment of the existing classifier; changes no model.

Criteria are fixed below. Temperature and thresholds are chosen on out-of-fold
training predictions only; the evaluation split is used once, for reporting.
Usage: python -m scripts.assess_reliability [--out docs/reliability_assessment.json]
"""
import argparse
import hashlib
import io
import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from src.app import LOW_CONFIDENCE_THRESHOLD, MIN_KNOWN_WORDS
from src.artifacts import known_words
from src.train import DATA_PATH, RANDOM_SEED, REGULARIZATION_C

CRITERIA = {
    "leakage_macro_f1_effect_max": 0.01,
    "split_seed_macro_f1_min": 0.75,
    "later_id_macro_f1_min": 0.75,
    "ece_max": 0.05,
    "accepted_accuracy_min": 0.90,
    "class_f1_min": 0.60,
    "ood_flagged_min": 0.90,
    # Same mark as other out-of-place input; added after the first measurement, 2026-12-23.
    "unknown_category_flagged_min": 0.90,
}
NEAR_DUPLICATE_COSINE = 0.90
# Small hand-written probe set: indicative only, not a sampled OOD benchmark.
OOD = {
    "no_known_terms": ["zzqx vbnmk qwrtp", "12345 67890", "!!! ??? ...", "\U0001F600 \U0001F600", "the and of to"],
    "off_topic": [
        "The recipe calls for two cups of flour and a pinch of salt.",
        "Our football team won the championship game last night.",
        "The hiking trail was muddy after the rain but the view was great.",
        "Please water the tomatoes while I am on vacation.",
        "My cat has been sleeping on the windowsill all afternoon.",
        "The museum exhibit on dinosaurs opens next Saturday.",
        "Can you recommend a good science fiction novel?",
        "The train to Boston was delayed because of snow."],
    "other_complaint": [
        "My airline lost my luggage and will not return my calls.",
        "The restaurant served cold food and the waiter was rude.",
        "My new phone screen cracked after one day and the store refused a replacement.",
        "The landlord has not repaired the heating in my apartment.",
        "My internet provider keeps dropping the connection every evening."],
    "non_english": [
        "El banco me cobro una comision que no reconozco en mi cuenta.",
        "Mon pret immobilier a ete refuse sans explication.",
        "Die Bank hat mein Konto ohne Grund gesperrt."],
}

# Written after the known-word rule was fixed and before it was measured.
FRESH_OOD = {
    "one_familiar_word": [
        "Meine Kreditkarte wurde gestohlen und die Bank antwortet nicht.",
        "Der Kredit wurde abgelehnt, niemand erklaert warum.",
        "Il mio mortgage non funziona e nessuno risponde.",
        "The otter balanced a pebble beside the frozen mortgage pond.",
        "Knitting needles, yarn, buttons, and a student sweater."],
    "longer_off_topic": [
        "We went to the bank of the river, sat down, and paid attention to the birds before the rain started.",
        "My sister sent me a letter from Italy about the food, the weather, and the people she met on the trip.",
        "The school asked every student to bring a report on whales, with pictures and a short account of their habitat.",
        "The company picnic was moved to Friday because the park was closed, and everyone received a free shirt.",
        "The old car made a strange noise every time I turned left, so I sold it to a collector last month."],
}


def reviewable(pipeline, texts, conf):
    """Confidence as the service gate sees it: zero when too few words are known."""
    known = np.array([known_words(pipeline, text) for text in texts])
    return np.where(known < MIN_KNOWN_WORDS, 0.0, conf)


def probe(pipeline, groups):
    result = {}
    for group, texts in groups.items():
        conf = pipeline.predict_proba(texts).max(1)
        flagged = reviewable(pipeline, texts, conf) < LOW_CONFIDENCE_THRESHOLD
        result[group] = {"n": len(texts), "flagged": int(flagged.sum()),
                         "flagged_by_confidence_alone": int((conf < LOW_CONFIDENCE_THRESHOLD).sum()),
                         "max_accepted_confidence": round(float(conf[~flagged].max()), 4) if (~flagged).any() else None}
    return result


def model():
    """Same configuration as src.train; tests assert the two stay identical."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, stop_words="english")),
        ("clf", LogisticRegression(C=REGULARIZATION_C, max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
    ])


def macro(y, pred):
    return float(f1_score(y, pred, average="macro"))


def ece(conf, correct, bins=10):
    """Top-label expected calibration error, equal-width bins."""
    index = np.minimum((np.asarray(conf) * bins).astype(int), bins - 1)
    return float(sum((index == b).mean() * abs(conf[index == b].mean() - correct[index == b].mean())
                     for b in np.unique(index)))


def rescale(proba, temperature):
    logits = np.log(np.clip(proba, 1e-12, 1)) / temperature
    scaled = np.exp(logits - logits.max(axis=1, keepdims=True))
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(proba, target):
    rows = np.arange(len(target))
    return float(minimize_scalar(
        lambda t: -np.log(np.clip(rescale(proba, t)[rows, target], 1e-12, 1)).mean(),
        bounds=(0.05, 5), method="bounded").x)


def threshold_for_accuracy(conf, correct, target):
    """Lowest threshold whose accepted set meets the target accuracy."""
    order = np.argsort(-conf, kind="stable")
    accuracy = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    # Only cut where confidence changes, so ties are accepted together.
    last = np.append(conf[order][1:] != conf[order][:-1], True)
    valid = np.flatnonzero((accuracy >= target) & last)
    return float(conf[order][valid[-1]]) if len(valid) else None


def selective(conf, correct, threshold):
    accepted = conf >= threshold
    errors = ~correct
    return {"threshold": round(float(threshold), 4),
            "coverage": round(float(accepted.mean()), 4),
            "accepted_accuracy": round(float(correct[accepted].mean()), 4) if accepted.any() else None,
            "flagged_accuracy": round(float(correct[~accepted].mean()), 4) if (~accepted).any() else None,
            "errors_caught": round(float((errors & ~accepted).sum() / max(errors.sum(), 1)), 4)}


def normalize(text):
    return (text.str.lower().str.replace(r"\bx+\b|\d+|[^a-z0-9]+", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True).str.strip())


def unknown_category(train, test):
    """Leave each category out of training, then score its complaints with the review rule.

    No correct label exists for them, so every one accepted automatically is an error.
    """
    per_category, flagged_total = {}, 0
    for category in sorted(test["label"].unique()):
        known = train[train["label"] != category]
        pipe = model().fit(known["narrative"], known["label"])
        texts = test.loc[test["label"] == category, "narrative"]
        conf = pipe.predict_proba(texts).max(1)
        flagged = reviewable(pipe, texts, conf) < LOW_CONFIDENCE_THRESHOLD
        flagged_total += int(flagged.sum())
        per_category[category] = {"n": len(texts), "flagged": round(float(flagged.mean()), 4),
                                  "accepted_at_or_above_0.90": int((~flagged & (conf >= .9)).sum())}
    return {"n": len(test), "flagged_rate": round(flagged_total / len(test), 4), "per_category": per_category}


def assess():
    data = DATA_PATH.read_bytes()
    df = pd.read_csv(io.BytesIO(data), compression="xz" if DATA_PATH.suffix == ".xz" else None)
    train, test = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=RANDOM_SEED)
    pipe = model().fit(train["narrative"], train["label"])
    classes = pipe.classes_
    proba = pipe.predict_proba(test["narrative"])
    pred, y = classes[proba.argmax(1)], test["label"].to_numpy()
    conf, correct = proba.max(1), pred == y
    gated = reviewable(pipe, test["narrative"], conf)
    base = macro(y, pred)

    # Partition integrity: repeated templates across the split.
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    a = vec.fit_transform(normalize(train["narrative"]))
    b = vec.transform(normalize(test["narrative"]))
    # In blocks: the full similarity matrix does not fit in memory.
    nearest = np.concatenate([(b[i:i + 500] @ a.T).max(axis=1).toarray().ravel() for i in range(0, b.shape[0], 500)])
    dup = nearest >= NEAR_DUPLICATE_COSINE
    clean = macro(y[~dup], pred[~dup])
    partition = {"near_duplicate_test_rows": int(dup.sum()), "share": round(float(dup.mean()), 4),
                 "accuracy_near_duplicates": round(float(correct[dup].mean()), 4) if dup.any() else None,
                 "accuracy_others": round(float(correct[~dup].mean()), 4),
                 "macro_f1_without_them": round(clean, 4), "macro_f1_effect": round(base - clean, 4)}

    # Reproducibility: sampling noise and split choice.
    rng = np.random.default_rng(RANDOM_SEED)
    boot = [macro(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
    seeds = {}
    for seed in range(5):
        tr, te = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)
        seeds[seed] = round(macro(te["label"], model().fit(tr["narrative"], tr["label"]).predict(te["narrative"])), 4)

    # Approximate temporal check: complaint IDs increase over time; no dates are tracked.
    ordered = df.sort_values("complaint_id")
    cut = int(len(ordered) * 0.8)
    old, new = ordered.iloc[:cut], ordered.iloc[cut:]
    later = macro(new["label"], model().fit(old["narrative"], old["label"]).predict(new["narrative"]))

    # Calibration and thresholds: selected out-of-fold on training rows only.
    folds = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)
    oof = cross_val_predict(model(), train["narrative"], train["label"], cv=folds, method="predict_proba")
    target = np.searchsorted(classes, train["label"].to_numpy())
    oof_correct = oof.argmax(1) == target
    temperature = fit_temperature(oof, target)
    goal = CRITERIA["accepted_accuracy_min"]
    cutoff = threshold_for_accuracy(oof.max(1), oof_correct, goal)
    scaled = rescale(proba, temperature).max(1)
    calibration = {"ece": round(ece(conf, correct), 4), "mean_confidence": round(float(conf.mean()), 4),
                   "accuracy": round(float(correct.mean()), 4), "temperature": round(temperature, 4),
                   "ece_after_temperature": round(ece(scaled, correct), 4)}
    selection = {"current": selective(gated, correct, LOW_CONFIDENCE_THRESHOLD),
                 "confidence_alone": selective(conf, correct, LOW_CONFIDENCE_THRESHOLD),
                 "for_target_accuracy": selective(conf, correct, cutoff) if cutoff is not None else None,
                 "curve": [selective(conf, correct, t) for t in (0, .2, .3, .4, .5, .6, .7, .8)]}

    accepted = gated >= LOW_CONFIDENCE_THRESHOLD
    f1s = f1_score(y, pred, average=None, labels=classes)
    per_class = {c: {"f1": round(float(f), 4), "support": int((y == c).sum()),
                     "flagged": round(float((~accepted[y == c]).mean()), 4),
                     "accepted_recall": round(float(correct[(y == c) & accepted].mean()), 4)}
                 for c, f in zip(classes, f1s)}

    ood, fresh = probe(pipe, OOD), probe(pipe, FRESH_OOD)

    wrong = ~correct
    failures = {"errors": int(wrong.sum()), "accepted_errors": int((wrong & accepted).sum()),
                "errors_at_or_above_0.80": int((wrong & (conf >= .8)).sum()),
                "true_label_ranked_second": int((classes[np.argsort(-proba, axis=1)[:, 1]][wrong] == y[wrong]).sum()),
                "top_pairs": [{"true": t, "predicted": p, "n": n} for (t, p), n in
                              Counter(zip(y[wrong], pred[wrong])).most_common(6)]}

    unknown = unknown_category(train, test)
    rate = sum(g["flagged"] for g in ood.values()) / sum(g["n"] for g in ood.values())
    checks = {
        "partition_integrity": abs(base - clean) <= CRITERIA["leakage_macro_f1_effect_max"],
        "split_reproducibility": min(seeds.values()) >= CRITERIA["split_seed_macro_f1_min"],
        "later_id_performance": later >= CRITERIA["later_id_macro_f1_min"],
        "calibration": calibration["ece"] <= CRITERIA["ece_max"],
        "accepted_accuracy_at_current_threshold": selection["current"]["accepted_accuracy"] >= goal,
        "class_level": min(f1s) >= CRITERIA["class_f1_min"],
        "ood_escalation": rate >= CRITERIA["ood_flagged_min"],
        "unknown_category": unknown["flagged_rate"] >= CRITERIA["unknown_category_flagged_min"],
    }
    return {"dataset_sha256": hashlib.sha256(data).hexdigest(), "criteria": CRITERIA,
            "checks": {k: bool(v) for k, v in checks.items()}, "macro_f1": round(base, 4),
            "partition": partition,
            "reproducibility": {"bootstrap_95": [round(float(q), 4) for q in np.percentile(boot, [2.5, 97.5])],
                                "split_seeds": seeds},
            "later_id": {"macro_f1": round(later, 4), "n_test": len(new)},
            "calibration": calibration, "selective": selection, "per_class": per_class,
            "ood": {**ood, "flagged_rate": round(rate, 4)},
            "fresh_ood": fresh, "unknown_category": unknown, "failures": failures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    args = parser.parse_args()
    text = json.dumps(assess(), indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text + "\n")
