# Model Card — Complaint Triage Classifier

## Purpose
Routes an incoming customer complaint (free-text narrative) to one of 9
product categories, for support-queue triage. Not a decisioning system —
output is a routing suggestion with a confidence score and a low-confidence
flag for human review.

## Data
- Source: CFPB Consumer Complaint Database (public domain, consumerfinance.gov)
- Sample: ~130K rows pulled from the bulk database, filtered to complaints
  with a consumer-submitted narrative present (~24% of raw volume — the rest
  are withheld from public release for privacy)
- After consolidating renamed product categories and capping the largest
  classes at 3,000 examples: **12,798 rows across 9 categories**
- Split: 80/20 train/test, stratified by label, seed=42

## Model
- TF-IDF (unigrams + bigrams, 20K features, min_df=2, English stop words)
  → multinomial logistic regression, class-balanced weighting
- Chosen over a fine-tuned transformer deliberately: sub-second CPU inference,
  no hosting/GPU dependency, and a linear model's per-feature coefficients are
  directly inspectable — meaningful for a workflow adjacent to consumer
  complaint handling, where "why did the model route it here" needs a real
  answer.

## Results
Macro F1 **0.760** vs. a majority-class baseline of **0.042** (classes
range from 302 to 3,000 rows; macro averaging weights them equally, which is
why majority-class guessing scores so low). Full per-class breakdown: `docs/results.md`.

On 9,201 unseen complaints from July and August 2026, macro F1 was **0.745** and
accuracy on accepted complaints was 88.1%: see
[archive evaluation](archive_evaluation.md).

## Known limitations
- **Smallest class underperforms**: Payday/title/personal loan (60 test
  examples) scores F1 0.49 — not enough training signal. In production this
  class needs either more data or a rule-based fallback rather than trusting
  the model.
- **Text-only**: doesn't use `company`, `state`, `channel`, or `timely`
  fields, which likely carry additional signal — noted as a next iteration,
  not built here.
- **Sample, not full corpus**: trained on a ~131K-row slice of a
  multi-million-row database via byte-range sampling across three points in
  the file (not a proper random sample of the full history) — real
  deployment should retrain on the complete dataset or a properly stratified
  sample.
- **English-only**, no handling for non-English narratives.

## Ethical / governance notes
- Uses published CFPB data, which is subject to upstream redaction.
  Application-level PII detection/redaction is not implemented; residual privacy
  risks remain. Do not submit sensitive personal information.
- `low_confidence` flag (threshold 0.54) sends about 40% of complaints to review
  and catches 71% of errors on the existing split ([reliability assessment](reliability_assessment.md)).
  It is also set when fewer than 5 known words are present.
  It is intended to route to a human rather than silently misrouting — mirrors the escalation-gate
  pattern in the `rag-capstone-qa` project. Triage suggestions below
  threshold should not be auto-actioned.
- This is a routing aid, not a determination of complaint validity or
  company fault — no field in the model output should be read as either.
