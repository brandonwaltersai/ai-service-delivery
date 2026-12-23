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

The served model, thresholds and tracked dataset are unchanged. Adoption needs a
decision on where the 2026 training text is kept: about 119 MB, or 36 MB
compressed. It is not committed here.

SHA-256 of the archives used:

| Export | SHA-256 |
|---|---|
| January and February | `437eee7adcc3e4342d1eafd8d716c4ef149e29c6a68c5ce3c379d1dc82c14b22` |
| March | `0d337dac973d1fdf874c1d9cd5909502bb29a71334543572f0b1aedcd5a58d24` |
| April | `6f2ef5624c1bd76abcf2d39f693a0571c91fc8c08edf4dd7338516a3f913b30c` |
| May | `311fe537afac63230d52f41529bb91361ce5a9844d7450866538bb0456bceade` |
| June | `3021c8af9eeed4971a92f15be21c7ce08cf3c1337151de255e5b12bf782049df` |
