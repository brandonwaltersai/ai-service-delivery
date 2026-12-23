# Reliability assessment

Measured on the original model, before service version 2.0.0. The current model is
reported in [retraining](retraining_2026.md).

Project Mastery 2027, Pillar III, applied to the Pillar II complaint
classifier at main commit `672df34`. Assessment only: the model, API and
0.35 threshold are unchanged. Raw output:
[`reliability_assessment.json`](reliability_assessment.json).

```bash
python -m scripts.assess_reliability
```

The JSON and the results below record the original assessment at 0.35. The
script reads the service threshold, so running it now reports the current
escalation rules, not these figures.

## Shared evaluation standard

1. State pass criteria before measuring, and report every failure.
2. Fit temperatures and thresholds on out-of-fold training predictions.
   Use the evaluation split for reporting only.
3. Report coverage with accuracy; neither is meaningful alone.
4. Report per-class results next to any aggregate.
5. Record the dataset SHA-256, seed and pinned environment.
6. Label small or hand-written probe sets as indicative.

## Results

| Check | Criterion | Measured | Outcome |
|---|---|---|---|
| Partition integrity | Near-duplicates move macro F1 by at most 0.01 | 0.0079 | Pass |
| Split reproducibility | Macro F1 at least 0.75 on 5 other split seeds | 0.7626 to 0.7691 | Pass |
| Later complaints | Macro F1 at least 0.75 on the highest 20% of IDs | 0.7651 | Pass |
| Out-of-distribution escalation | At least 90% flagged | 19 of 21 | Pass, indicative only |
| Calibration | ECE at most 0.05 | 0.1796 | **Fail** |
| Accepted accuracy at 0.35 | At least 90% | 84.8% | **Fail** |
| Class level | Every class F1 at least 0.60 | Payday loans 0.481 | **Fail** |

## Findings

**Confidence is too low, not too high.** Mean confidence is 0.615 against
79.5% accuracy. A single temperature of 0.58, fitted on training rows,
reduces ECE to 0.0445. If adopted, any threshold must be derived again on the
rescaled scores.

**The 0.35 threshold catches 38% of errors.** 327 of 526 errors are accepted
without review.

| Threshold | Accepted automatically | Accuracy when accepted | Errors caught |
|---:|---:|---:|---:|
| 0.35 (current) | 83.9% | 84.8% | 37.8% |
| 0.5389 (from training rows, 90% target) | 60.0% | 89.98% | 70.7% |
| 0.60 | 52.7% | 91.8% | 78.9% |

The 0.5389 threshold narrowly misses 90% on the evaluation split. Raising the
threshold increases human review from 16% to about 40% of complaints, so it is
an operating decision, not a defect fix.

**Payday loans remain the weakest class.** F1 is 0.481 on 60 examples. Of
those the service accepts, it gets 65.7% right.

**One familiar word can produce high confidence.** The German sentence "Die
Bank hat mein Konto ohne Grund gesperrt." scored 0.936 because "bank" is its
only known term. A flour recipe scored 0.571 on "calls" alone. Confidence
does not detect unfamiliar input reliably, despite the check passing.

**Most errors are between neighbouring categories.** Debt collection
predicted as credit reporting is the largest group (89). The correct label
ranks second in 340 of 526 errors, so showing reviewers the top two has value.
33 errors have confidence of at least 0.80.

**Near-duplicates flatter the score slightly.** 176 test rows (6.9%) have a
training row with cosine similarity of at least 0.90. Without them macro F1 is
0.7524, close to the 0.75 floor.

## Limits

- Bootstrap 95% interval for macro F1 on this split: 0.738 to 0.780.
- The seed and later-ID splits were not deduplicated, so they share the
  near-duplicate effect.
- Complaint ID is a proxy for time. No dates are tracked; this is not an
  independent temporal validation.
- The probe set has 21 hand-written inputs and is not a benchmark.
- Escalation is measured against labels. No human reviewer was involved.
- Identical code and data gave container macro F1 of 0.7603 in CI run
  51211900951 and 0.7607 in run 51213222407. The cause is not established. The
  difference is far below the sampling interval above.

## Follow-up: threshold raised to 0.54

The owner approved the higher review load on 2026-12-22. 0.54 is the 0.5389
value derived from training rows, rounded. The model is unchanged.

| Measure on the same split | 0.35 | 0.54 |
|---|---:|---:|
| Accepted automatically | 83.9% | 59.8% |
| Accuracy when accepted | 84.8% | 90.01% |
| Errors caught | 37.8% | 70.9% |
| Errors accepted without review | 327 | 153 |
| Payday loans sent to review | 41.7% | 76.7% |

Accepted accuracy now meets the 90% criterion, but only just: treat it as
about 90%, not a guarantee. Calibration and the weakest-class check still
fail. The recipe (0.571) and German (0.936) probes are still accepted.

## Follow-up: minimum of 5 known words

A complaint is now also flagged when it contains fewer than 5 distinct
non-stop words from the model vocabulary, whatever its confidence. Responses
include `known_words` so a reviewer can see why.

The cutoff was chosen on out-of-fold training predictions. Accepted
complaints below 5 known words were 59% correct (22 rows), worse than the 64%
for complaints already sent to review. At a cutoff of 6 they were 71%
correct (41 rows). Those counts are small.

| Measure | 0.54 alone | With 5 known words |
|---|---:|---:|
| Original probes flagged | 19 of 21 | 21 of 21 |
| Fresh probes, one familiar word | 1 of 5 | 5 of 5 |
| Fresh probes, longer off-topic text | 4 of 5 | 4 of 5 |
| Accepted automatically (evaluation split) | 59.8% | 59.4% |
| Accuracy when accepted | 90.01% | 90.13% |
| Errors accepted without review | 153 | 150 |

The rule was prompted by two of the original probes, so the fresh ones,
written before measurement, are the fairer test. On real complaints the effect
is small: 12 more reviews, 3 of them errors. It does not detect longer
off-topic text that uses familiar words; one such probe was accepted at 0.76.
The evaluation split has now informed several reports, so further changes need
new data for an unbiased estimate.

## Disposition

Suitable as a local reference service with human review. The confidence score
must not be read as a probability, and the results do not support unattended
routing. Production remains out of scope.
