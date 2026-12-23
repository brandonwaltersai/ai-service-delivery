# Evaluation on unseen complaints

Measured on the original model, before service version 2.0.0. The current model is
reported in [retraining](retraining_2026.md).

Project Mastery 2027, Pillar III. The released classifier, scored once on
complaints received after everything in the tracked dataset. No retraining and
no threshold changes. Raw output: [`archive_evaluation.json`](archive_evaluation.json).

## Result

| Measure | Criterion | Existing split | Unseen complaints | Outcome |
|---|---|---:|---:|---|
| Macro F1 | At least 0.75 | 0.7603 | 0.7447 | **Fail** |
| Accuracy when accepted | At least 90% | 90.1% | 88.1% | **Fail** |
| Calibration error (ECE) | At most 0.05 | 0.180 | 0.174 | **Fail** |
| Weakest class F1 | At least 0.60 | 0.481 | 0.514 | **Fail** |
| Errors caught by review | None set | 71.5% | 69.7% | |
| Sent to review | None set | 40.6% | 41.9% | |

Bootstrap 95% intervals: macro F1 0.734 to 0.755, accepted accuracy 87.2% to
89.0%. The macro F1 shortfall is within sampling noise; the accepted accuracy
shortfall is not. 638 of 2,103 errors were accepted without review.

## What it shows

**The class mix explains the accepted accuracy.** Weighted to the tracked
dataset's mix, accepted accuracy is 90.6%. In this sample credit reporting is
3% of complaints, against 23% in the tracked data, and the model still predicts
it often. Only 36% of its credit reporting predictions are right, or 47% of
those it accepts without review. Debt collection is the main source (269 errors).

**Payday loans did better, on far more data.** F1 is 0.579 on 406 complaints,
against 0.481 on 60. It still fails, and 70% are sent to review.

**The known-word rule barely matters here.** It added 6 reviews in 9,201
complaints, 5 of them correct predictions. It protects against odd input only.

## Data

CFPB narratives archive, July and August 2026 exports. SHA-256:

- July: `aafebbaaf0962c3d29532411ac2133c01bae830b7ea6ed1931a6e42278437d18`
- August: `c64b8147b499d6236d7d591bfdbe8db45af80694a1afb6bd6a739f2789b8b2b1`

9,201 complaints were scored: 9,200 from July and 1 from August. Excluded:
1,329,173 without a narrative, 347 repeating tracked text, 365 repeating
within the archive, and 90 in a product the model does not cover ("Debt or
credit management"). CFPB stopped publishing narratives on August 14, 2026.

```bash
python -m src.train
python -m scripts.evaluate_archive CCDB_Export_20_July_2026.zip CCDB_Export_21_August_2026.zip
```

## Limits

- One month of data. Consumers chose to publish their narratives, so the mix
  may not match any real support queue.
- Repeats are removed only when the text matches exactly after normalization.
- This data has now been used. A model or threshold chosen from these results
  needs different data for a fair test; earlier 2026 months are available.

## Disposition

GO stands only as a local reference service with human review. The 0.75 floor in
CI remains a regression guard on the existing split; it does not show that new
complaints reach 0.75. Production remains out of scope.
