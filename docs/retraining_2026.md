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
