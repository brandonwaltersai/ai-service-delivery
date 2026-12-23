# Evaluation Results

These are the original model's results, kept for reference. The current model is
reported in [retraining](retraining_2026.md). To reproduce the results below, use commit b34a94e or
earlier.

Trained and evaluated on an 80/20 stratified split of the 12,798-row cleaned
dataset (10,238 train / 2,560 test). Full run: `python -m src.train`.

| Metric | Baseline (majority class) | Model |
|---|---:|---:|
| Macro F1 | 0.042 | **0.760** |
| Weighted F1 | — | **0.795** |

## Per-class F1

| Category | Precision | Recall | F1 | Test support |
|---|---:|---:|---:|---:|
| Mortgage | 0.918 | 0.938 | **0.928** | 240 |
| Student loan | 0.864 | 0.856 | 0.860 | 111 |
| Credit reporting | 0.786 | 0.852 | 0.818 | 600 |
| Debt collection | 0.846 | 0.740 | 0.789 | 600 |
| Checking or savings account | 0.767 | 0.801 | 0.783 | 316 |
| Credit card | 0.784 | 0.755 | 0.769 | 384 |
| Money transfer/virtual currency | 0.737 | 0.778 | 0.757 | 162 |
| Vehicle loan or lease | 0.648 | 0.655 | 0.651 | 87 |
| Payday/title/personal loan | 0.451 | 0.533 | **0.489** | 60 |

## Reading the numbers

- The gap between **Mortgage (F1 0.93)** and **Payday/title/personal loan
  (F1 0.49)** tracks training support almost exactly (1,199 vs. 302 raw
  examples before the 80/20 split) — this isn't a modeling failure so much
  as a labeled-data problem, and it's the honest next step: either collect
  more payday-loan examples or don't trust this category's predictions
  without a human check.
- Debt collection has the largest precision/recall gap (0.846 / 0.740) — the
  model is conservative here, under-calling debt collection in favor of
  adjacent categories (credit reporting, credit card) it's more confident
  about.

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
## Cleaned dataset is tracked; raw sample is not included.
python -m src.train       # trains + writes model bundle and offline metrics JSON
python -m pytest tests/ -v
```

The table above preserves the original evaluation, with two corrections: vehicle
loan support is 87, not 117 (the classes must sum to 2,560), and weighted F1
0.7949 rounds to 0.795. A 2026-12-22 local repeat
on the tracked dataset reproduced macro F1 0.7603, weighted F1 0.7949 and
majority baseline 0.0422 before and after artifact changes. See
[service lifecycle](service_lifecycle.md) for the measured run and its limits.
