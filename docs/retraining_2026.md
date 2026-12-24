# Retraining on 2026 complaints

## Protocol, fixed before any training

1. **Data.** CFPB archive exports for January to May 2026, plus the tracked
   dataset. Complaints already tracked, and repeated text, are removed. June
   2026 is not opened until step 4. July was used to find the problem, so it is
   reported for information only.
2. **Candidates.** The model family is unchanged (TF-IDF and logistic
   regression). Training data is one of: tracked only; tracked plus 2026 capped
   at 3,000 per class; tracked plus all 2026; 2026 only. Regularization C is 1
   (current), 3 or 10.
3. **Selection.** Train on data up to April and score May. Among candidates
   within 0.005 of the best macro F1, take the smallest dataset, then the
   lowest calibration error. Refit the winner with May included. Choose the
   review threshold on out-of-fold training predictions as the lowest that
   gives 90% accuracy when accepted.
4. **Test.** Score June once with the current and the new model.
5. **Release rule.** Propose the new model only if its macro F1 on June beats
   the current model's, with a paired bootstrap 95% interval above zero. The
   four existing criteria (macro F1 0.75, accepted accuracy 90%, calibration
   error 0.05, weakest class F1 0.60) are reported either way.

## Selection on May

| Training data | Rows | C = 1 | C = 3 | C = 10 |
|---|---:|---:|---:|---:|
| Tracked only | 12,798 | 0.736 | 0.739 | 0.730 |
| Tracked plus 2026, capped | 26,933 | 0.766 | 0.759 | 0.747 |
| Tracked plus all 2026 | 80,021 | 0.778 | 0.776 | 0.767 |
| 2026 only | 67,223 | **0.781** | 0.780 | 0.776 |

Values are macro F1. All three 2026-only candidates are within 0.005 of the
best, so the rule picks the lowest calibration error: 2026 only, C = 10.
Refitted with May it has 82,562 training rows and a review threshold of 0.71.

## Test on June, scored once

14,870 complaints. Full output: [`retraining_2026.json`](retraining_2026.json).

| Measure | Criterion | Current | New | New model |
|---|---|---:|---:|---|
| Macro F1 | At least 0.75 | 0.738 | 0.782 | Pass |
| Calibration error (ECE) | At most 0.05 | 0.175 | 0.034 | Pass |
| Accuracy when accepted | At least 90% | 87.8% | 89.7% | **Fail**, narrowly |
| Weakest class F1 | At least 0.60 | 0.413 | 0.587 | **Fail**, narrowly |
| Sent to review | None set | 42.6% | 24.3% | |
| Errors accepted without review | None set | 1,044 | 1,157 | |

The macro F1 gain is 0.043, with a paired 95% interval of 0.036 to 0.051.
**The release rule is met.** Every class improved. Payday loans rose from 0.568
to 0.632; credit reporting, now the weakest, rose from 0.413 to 0.587.

The new model accepts far more complaints, so the number of errors accepted
without review rises by 11% even though the error rate falls. A higher
threshold would reverse that at the cost of more review.

July, already used to find the problem, agrees: 0.740 to 0.789.

## Limits

- Accepted accuracy has a 95% interval of 89.1% to 90.3%, so it is about 90%.
- June is now used. No later full month of narratives exists, because CFPB
  stopped publishing them on August 14, 2026.
- Consumers chose to publish these narratives, so the class mix may not match a
  real support queue.
- Repeats are removed only when the text matches exactly after normalization.

## Status

Adopted in service version 2.0.0; see below. The table above was measured before
adoption, with the original model as the current one.

SHA-256 of the archives used:

| Export | SHA-256 |
|---|---|
| January and February | `437eee7adcc3e4342d1eafd8d716c4ef149e29c6a68c5ce3c379d1dc82c14b22` |
| March | `0d337dac973d1fdf874c1d9cd5909502bb29a71334543572f0b1aedcd5a58d24` |
| April | `6f2ef5624c1bd76abcf2d39f693a0571c91fc8c08edf4dd7338516a3f913b30c` |
| May | `311fe537afac63230d52f41529bb91361ce5a9844d7450866538bb0456bceade` |
| June | `3021c8af9eeed4971a92f15be21c7ce08cf3c1337151de255e5b12bf782049df` |

## Adoption, service version 2.0.0

`data/complaints_2026.csv.xz` holds the 82,562 training complaints: ID, label
and narrative only. It is rebuilt byte for byte from CFPB's archives, whose
checksums are enforced:

```bash
python -m scripts.build_dataset FOLDER_WITH_ARCHIVES
```

17 rows had an email address or a phone, card or long account-style number that
CFPB's redaction missed; these are masked.

The service trains on 80% of the data and keeps 20% for its bound evaluation, so
the served model is not the exact one tested above. It was checked on June for
confirmation, not selection:

| Measure | Own test split (16,513) | June (14,870) |
|---|---:|---:|
| Macro F1 | 0.789 | 0.781 |
| Calibration error | 0.021 | 0.031 |
| Accuracy when accepted | 90.8% | 89.8% |
| Weakest class F1 (credit reporting) | 0.611 | 0.589 |
| Sent to review | 24.7% | 25.0% |

Seven of eight [reliability checks](reliability_assessment_2026.json) pass on its own
test split. The eighth, added on 2026-12-23, fails: see below. On June, accepted
accuracy and the weakest class still narrowly miss.

**Complaints from a category the model was never taught are often accepted.** Each
category was left out of training in turn and its test complaints scored with the
review rule. No correct label exists for them, so all should go to review. The mark
is the existing one for out-of-place input: at least 90% flagged.

| Category left out | Complaints | Flagged | Accepted at 0.90 or more |
|---|---:|---:|---:|
| Money transfer/virtual currency | 1,518 | 29.5% | 650 |
| Checking or savings account | 3,181 | 40.5% | 979 |
| Credit card | 3,316 | 53.3% | 655 |
| Vehicle loan or lease | 910 | 55.6% | 175 |
| Credit reporting | 379 | 61.7% | 68 |
| Payday/title/personal loan | 656 | 62.8% | 96 |
| Student loan | 630 | 65.7% | 78 |
| Debt collection | 4,750 | 70.0% | 537 |
| Mortgage | 1,173 | 73.7% | 75 |
| **All** | **16,513** | **56.1%** | **3,313** |

This is a stress test. Real unknown categories are rarer and may look less like the
known ones, and the threshold was not chosen again for each run. The check was added
after a first measurement showed the problem, so it records a known weakness rather
than testing a prediction. "Debt or credit management" complaints, excluded from the
archives above, are a real example: only 52.2% of 1,081 were flagged
([result](uncovered_category.md)). The model, threshold and
API are unchanged.

**Off-topic input is a weaker point than before.** The new model is more
confident in general. Two of five longer off-topic probes are accepted (one
before), at up to 0.95, and one complaint about a non-financial business is
accepted at 0.93. Inputs with fewer than 5 known words are still all flagged.

To roll back, restore the previous image and its artifact together, as described
in [service lifecycle](service_lifecycle.md).
