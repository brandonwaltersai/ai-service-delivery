# Complaint Triage Service

![tests](https://github.com/brandonwaltersai/ai-service-delivery/actions/workflows/tests.yml/badge.svg)

A text-classification service that routes incoming customer complaints to
the right product team — trained on the CFPB's public Consumer Complaint
Database, served as a FastAPI endpoint with a built-in low-confidence
escalation flag.

## The problem

Support teams that handle high volume across multiple product lines lose
time to manual triage — someone has to read each complaint and decide which
queue it belongs in before anyone can act on it. That's slow, inconsistent
across reviewers, and doesn't scale. The goal here isn't to replace that
judgment call, it's to make the *first pass* automatic and flag the cases
the model isn't sure about, so human attention goes where it's actually needed.

## The data

CFPB publishes its full complaint database (7GB+, millions of rows) at
[consumerfinance.gov](https://www.consumerfinance.gov/data-research/consumer-complaints/).
For this project I pulled a ~131K-row sample via byte-range requests across
three points in the bulk file (to avoid any single time period dominating),
kept the ~24% of complaints with a consumer-submitted narrative (the rest
are narrative-withheld for privacy), consolidated CFPB's several historical
renamings of the same product categories, and capped the largest classes so
"credit reporting" — the single largest category by volume — doesn't drown
out everything else. Final cleaned dataset: **12,798 rows across 9 categories**
(10,238 train / 2,560 test).

That was the original model. Since version 2.0.0 the service trains on 82,562
complaints from January to May 2026, rebuilt from CFPB's narratives archive by
[`scripts/build_dataset.py`](scripts/build_dataset.py). See
[`docs/retraining_2026.md`](docs/retraining_2026.md).

Full data lineage: [`src/data_prep.py`](src/data_prep.py).

## The model

TF-IDF (unigrams + bigrams) → logistic regression, class-balanced. Chosen
over a fine-tuned transformer on purpose: sub-second CPU inference, no
hosting/GPU dependency, and a linear model's coefficients are directly
inspectable — worth more than a few points of accuracy when the workflow is
adjacent to consumer complaint handling and "why did it route here" needs a
real, auditable answer, not a black box.

## Results

| | Baseline (majority class) | Model |
|---|---:|---:|
| Macro F1, own test split (16,513) | 0.050 | **0.789** |
| Macro F1, June 2026 complaints (14,870, not used in training) | not measured | **0.781** |

Full per-class breakdown, including where it's weak (small classes) and why:
[`docs/results.md`](docs/results.md). Governance notes, limitations, and
intended use: [`docs/model_card.md`](docs/model_card.md). How this was
actually delivered — charter, milestones, risk log: [`docs/delivery_case_study.md`](docs/delivery_case_study.md).

## What this demonstrates

Same governance instinct as [`rag-capstone-qa`](https://github.com/brandonwaltersai/rag-capstone-qa):
a `low_confidence` flag on every prediction (confidence below 0.71, or
fewer than 5 known words) means weak
routing decisions get surfaced for human review instead of silently acted
on. The model card documents exactly where the classifier is weakest
(the smallest class, by training volume) rather than only reporting the
aggregate score — an aggregate F1 alone would hide that.

## Project structure

```
src/
  data_prep.py   raw CFPB sample -> cleaned, labeled, balanced training set
  train.py       TF-IDF + logistic regression training + evaluation
  app.py         FastAPI service: /predict, /metrics, /health, /ready
  artifacts.py   trusted versioned artifact and readiness validation
tests/
  test_api.py    API tests against the real trained model
  test_api_contract.py  offline lifecycle regression tests
docs/
  results.md     full evaluation results
  model_card.md  scope, limitations, governance notes
  archive_evaluation.md  one-time test on unseen July 2026 complaints
  retraining_2026.md  protocol and June 2026 test of a retrained model
  reliability_assessment.md  calibration, risk vs. coverage, failure analysis
data/
  complaints_2026.csv.xz   current training data, January to May 2026
  complaints_clean.csv   the original dataset, kept for reproducing earlier results (public-domain data)
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m src.train              # trains the model (data/complaints_2026.csv.xz already included)
uvicorn src.app:app --host 127.0.0.1 --port 8000
python -m pytest tests/ -v
```

Train separately and serve a trusted immutable artifact. The versioned bundle
includes the fitted classifier, its evaluation metrics and the training-data
fingerprint. The artifact SHA-256 (model ID) appears in readiness, prediction
and metric responses. An older unversioned artifact must be rebuilt using
`python -m src.train`; do not serve it with the new schema.

See [Model-serving and release lifecycle](docs/service_lifecycle.md) for
container training, loopback-only serving, smoke testing, failure recovery and
rollback. `/health` is liveness; `/ready` requires a validated inference-capable
artifact. `/metrics` returns the evaluation metrics from the loaded artifact,
not runtime monitoring or an independently editable JSON file. The 0.71
threshold was chosen on training data; calibration error is about 0.03 on June 2026.

Offline API contract checks use a synthetic fixture:
`python -m unittest discover -s tests -p "test_api_contract.py" -v`.

This is a local reference service, not an authenticated multi-user production
deployment. CFPB upstream redaction is not application-level PII detection;
do not submit sensitive personal information. Treat serialized joblib artifacts
as trusted executable inputs only.

## Stack

Python · scikit-learn · FastAPI · pandas

## Author

Brandon Walters — [LinkedIn](https://www.linkedin.com/in/bw172b29208/)
