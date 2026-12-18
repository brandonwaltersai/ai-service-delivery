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
out everything else. Final training set: **12,798 rows across 9 categories**.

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
| Macro F1 | 0.042 | **0.760** |

Full per-class breakdown, including where it's weak (small classes) and why:
[`docs/results.md`](docs/results.md). Governance notes, limitations, and
intended use: [`docs/model_card.md`](docs/model_card.md). How this was
actually delivered — charter, milestones, risk log: [`docs/delivery_case_study.md`](docs/delivery_case_study.md).

## What this demonstrates

Same governance instinct as [`rag-capstone-qa`](https://github.com/brandonwaltersai/rag-capstone-qa):
a `low_confidence` flag on every prediction (threshold 0.35) means weak
routing decisions get surfaced for human review instead of silently acted
on. The model card documents exactly where the classifier is weakest
(the smallest class, by training volume) rather than only reporting the
aggregate score — an aggregate F1 alone would hide that.

## Project structure

```
src/
  data_prep.py   raw CFPB sample -> cleaned, labeled, balanced training set
  train.py       TF-IDF + logistic regression training + evaluation
  app.py         FastAPI service: /predict, /metrics, /health
tests/
  test_api.py    API tests against the real trained model
docs/
  results.md     full evaluation results
  model_card.md  scope, limitations, governance notes
data/
  complaints_clean.csv   the actual training set used (public-domain data)
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.train              # trains the model (data/complaints_clean.csv already included)
uvicorn src.app:app --reload     # serves on localhost:8000
python -m pytest tests/ -v
```

Train separately and serve a trusted versioned artifact. This example uses a
local named volume; choose a new volume for each model release.

```bash
docker build -t complaint-triage .
docker volume create complaint-triage-v1
docker run --rm -v complaint-triage-v1:/artifacts \
  -v "$(pwd)/data:/data:ro" complaint-triage python -m src.train
docker run --rm -p 127.0.0.1:8000:8000 \
  -v complaint-triage-v1:/artifacts:ro complaint-triage
```

`/health` checks liveness; `/ready` verifies the trusted model can load.
`/metrics` serves saved evaluation results, not live monitoring. Requests reject
blank, oversized narratives and invalid top-k values. The 0.35 threshold is
a historical heuristic, not a calibrated risk guarantee.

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
