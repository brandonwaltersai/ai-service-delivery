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

## Result, scored once on 2026-12-23

**Fail.** 564 of 1,081 complaints (52.2%) went to review, against a mark of 90%. The
lower bound is 49.6%. Full output: [`uncovered_category.json`](uncovered_category.json).

The other 517 were routed automatically, all wrongly, and 264 of them had confidence of
0.90 or more.

| Routed to | Complaints |
|---|---:|
| Debt collection | 256 |
| Credit reporting | 91 |
| Credit card | 60 |
| Payday/title/personal loan | 33 |
| Mortgage | 28 |
| Checking or savings account | 22 |
| Vehicle loan or lease | 11 |
| Student loan | 8 |
| Money transfer/virtual currency | 8 |

Every archive shows the problem: between 46% and 62% flagged.

## What it means

- The earlier test that left out known categories (56.1% flagged) was a fair warning,
  not an exaggeration.
- Confidence and the known-word rule do not detect a missing category. These complaints
  use the same words as the ones the model knows.
- The product is small: 1,081 usable complaints over seven months. June alone had
  14,870 complaints in covered categories and 142 in this one.

## Options, none adopted

1. Add the product as a tenth category. The 992 complaints from January to June could
   train it. July has 89, too few to show 90% by itself.
2. Raise the review threshold. This sends more ordinary complaints to people as well.
3. Leave it, and tell reviewers of the debt collection queue to expect these.

These complaints have now been used. A fix chosen from this result needs other data for
a fair test, and CFPB stopped publishing narratives on August 14, 2026.
