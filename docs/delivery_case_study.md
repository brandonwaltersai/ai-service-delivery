# Delivery Case Study: Complaint Triage Service

This documents how this project was actually run — charter, scope, milestones,
risks, and outcome — as a delivery record, not just a model writeup. The
technical results are in [`results.md`](results.md); this is the project
management side of the same build.

## Charter

**Problem statement.** Support teams handling high complaint volume across
multiple product lines lose time to manual triage — every complaint needs a
human read before it can be routed. That doesn't scale, and it's inconsistent
across reviewers.

**Objective.** Automate the first-pass routing decision with a measurable
accuracy floor, and make the system's uncertainty visible rather than hidden
— a wrong confident prediction is worse than a flagged uncertain one.

**Success criteria (defined before training, not after):**
- Beat a majority-class baseline by a wide margin (not just "better than chance")
- Every prediction ships with a confidence score and a low-confidence flag,
  not just a label
- Full pipeline reproducible from raw data to served API in under 10 commands

## Scope

**In scope:** text-only classification from complaint narrative, a REST API
for real-time inference, a documented model card, a reproducible training
pipeline.

**Explicitly out of scope** (documented up front to prevent scope creep):
non-English narratives, structured-field features (company, state, channel),
production deployment infrastructure beyond a working Dockerfile, live
retraining/monitoring.

## Milestones

| Phase | Deliverable | Status |
|---|---|---|
| 1. Data sourcing | Byte-range sampling across 3 points in a 7GB public database to avoid time-period bias | Complete |
| 2. Data cleaning | Consolidated CFPB's historical category renames, capped class imbalance, deduplicated | Complete |
| 3. Baseline | Majority-class baseline established *before* the real model, to make the eventual lift measurable | Complete |
| 4. Model training | TF-IDF + logistic regression, stratified 80/20 split | Complete |
| 5. Evaluation | Per-class breakdown, not just aggregate F1 — surfaced the weak class explicitly | Complete |
| 6. API + tests | FastAPI service, 5 tests passing against the live trained model | Complete |
| 7. Documentation | Model card, results doc, this delivery record | Complete |

## Risk log

| Risk | Likelihood | Mitigation taken |
|---|---|---|
| Full 7GB source file wouldn't fit/wasn't needed | High (known going in) | Byte-range HTTP sampling instead of full download — 131K rows from 3 file regions rather than one contiguous (and time-biased) slice |
| Class imbalance (credit reporting dwarfs other categories) | High | Capped majority classes at 3,000 examples during cleaning, used class-balanced weighting in the model |
| Small classes would underperform silently | Medium — realized | Confirmed in evaluation: Payday/title/personal loan (302 raw examples) scored F1 0.49 vs. Mortgage's 0.93. Documented in the model card as a known limitation with a stated fix (more data or a rule-based fallback), not smoothed over in the top-line metric |
| Model overconfidence on bad input | Medium | `low_confidence` flag (threshold 0.35 at delivery, 0.54 since 2026-12-22) built into the API response by design, not bolted on after |

## Outcome

Shipped: macro F1 0.760 against a 0.042 baseline, 5/5 tests passing against
the live model, full pipeline reproducible via `python -m src.data_prep &&
python -m src.train`. The one open item carried forward rather than hidden:
the smallest class needs more labeled data before its predictions should be
trusted without human review — that's in the model card, not just this doc.

## Why this record exists

A PMP background means treating "did the model perform well" and "was this
delivered with defined scope, tracked risk, and an honest accounting of what
didn't work" as two different questions. This project answers both.
