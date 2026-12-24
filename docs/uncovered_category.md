# Complaints in a product the model does not cover

## Protocol, fixed before scoring

- **Question.** Does the service send "Debt or credit management" complaints to
  review? The model has no such category, so every one routed automatically is an
  error.
- **Data.** Those complaints from the CFPB archives for January to July 2026, whose
  checksums are already recorded in this repository. They were excluded from
  training and from every earlier test. Rows without a narrative and repeated texts
  are dropped and counted.
- **Model.** The released model and review rule: confidence 0.71 and at least 5
  known words. Nothing is trained, fitted or changed.
- **Mark.** The existing one for out-of-place input: at least 90% flagged. It passes
  only if the one-sided 95% exact lower bound also reaches 90%; between the two, the
  result is inconclusive.
- **Known beforehand.** Leaving out each known category in turn gave 56.1% flagged,
  and earlier tests counted 142 such complaints in June and 90 in July.
