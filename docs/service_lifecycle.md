# Model-serving and release lifecycle

Project Mastery 2027, Pillar II. This is a bounded local reference service;
not a public or multi-tenant production deployment.

## Baseline and demonstrated defects

Audited main commit `38ccaebb3d0dfc180d52a89fd42761284c260930`.
[GitHub CI run 50387338301](https://github.com/brandonwaltersai/ai-service-delivery/actions/runs/50387338301)
passed nine tests after full-data training (macro F1 0.760, weighted F1 0.795,
majority F1 0.042). On 2026-12-22, local tests reproduced two defects:
an unfitted pipeline reported readiness 200 but inference returned 503;
and an unrelated evaluation file returned 200 even when no model was
available. These are lifecycle defects, not demonstrated model-quality
failures. The existing architecture and threshold are unchanged.

Local repeat (Python 3.12.16, scikit-learn 1.8.0; both before and after
artifact changes, same tracked data and environment):

| Measure | Before | After |
|---|---:|---:|
| Training rows | 10,238 | 10,238 |
| Test rows | 2,560 | 2,560 |
| Labels | 9 | 9 |
| Majority macro F1 | 0.0422 | 0.0422 |
| Model macro F1 | 0.7603 | 0.7603 |
| Weighted F1 | 0.7949 | 0.7949 |

Per-class results and confusion matrix were also identical. Local
real-HTTP smoke: 100/100 successful requests across two known-answer
examples (median 2.505 ms, maximum 5.798 ms), then missing artifact
returned 503 for readiness, prediction and metrics while liveness stayed
200. After process restart with the original artifact, 20/20 requests
succeeded (median 3.423 ms, maximum 7.363 ms); model ID matched exactly.
These timings are sequential, loopback-only and not load/SLA evidence.
The model quality results use the existing evaluation split, not new
independent validation or calibration.

## Quality-gate defect and remediation

Until this change the 0.75 floor was asserted only by `tests/test_api.py`
against the model trained in the CI `test` job. The container job trains its
own release candidate, and its smoke check required only a macro F1 above
the majority baseline. Reproduced on 2026-12-22 by shuffling 25% of the
labels: the retrained model scored macro F1 0.5646 and still passed the
smoke check. The check now fails for any served artifact below the floor.
The floor reads the metrics stored in the trusted artifact; it does not
re-evaluate the model.

## Artifact contract

The trusted joblib bundle contains the fitted pipeline, ordered labels,
schema version 1, evaluation metrics, SHA-256 of training data, scikit-learn
version and split seed. Training validates its bundle before atomic
replacement; the server validates schema, runtime version, labels, metric
class count, and a real probability-vector probe before reporting ready.
All successful prediction, evaluation metric and readiness responses
carry the same full model ID (SHA-256 of the loaded artifact bytes).
The offline evaluation JSON is useful for reporting only; it is not read by
the API. The in-process cached artifact is immutable until restart.

A digest identifies bytes, not authenticity. Do not accept uploaded
joblib artifacts or expose a route to change them. Load only artifacts
built by a trusted operator and protect their storage. Version mismatch
or legacy bundles require retraining. Dependency versions are pinned to
the successful baseline CI installation; the Python image tag is still
mutable and dependency packages are not hash-locked, so byte-identical
cross-machine builds are not claimed.

## Train, verify, serve, recover and roll back

Use Python 3.11 on Linux or Docker. Run from the repository root. Choose a
new version name per candidate; never edit a serving release in place.

```bash
docker build -t complaint-triage:candidate .
mkdir -p releases/v1
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/data:ro" -v "$PWD/releases/v1:/artifacts" \
  complaint-triage:candidate python -m src.train
# Permit the fixed non-root serving user to read this trusted artifact.
chmod a+r releases/v1/triage_model.joblib
docker run -d --name complaint-triage --read-only \
  -p 127.0.0.1:8000:8000 -v "$PWD/releases/v1:/artifacts:ro" \
  complaint-triage:candidate
python scripts/smoke_service.py \
  --expected-id "$(sha256sum releases/v1/triage_model.joblib | cut -d' ' -f1)"
```

Use a release directory with traversal/read access for the container user.
Save the verified image ID (`docker image inspect`) and model SHA-256
with the candidate name, source commit and evaluation export in release
records. Retain each approved image and artifact directory. Promotion is
an operator decision after the gates below; no automatic promotion or
remote deployment. On failure, stop/remove the candidate container and
restart the last verified image with its corresponding read-only
artifact directory, then repeat the smoke check with its recorded model
ID. Never use an older model with an incompatible runtime; roll back
image and artifact together. With no verified previous version, stop the
service until remediation. A missing or invalid bundle deliberately returns
503 for readiness, prediction and metrics.

## Finite qualification gates

- Existing full-data tests and offline contract tests pass; macro F1 at
  least 0.75 on the existing split (narrow regression guard, not a new
  production acceptance threshold). `scripts/smoke_service.py` enforces this
  floor on the artifact being served, so it covers the container candidate
  and the operator procedure above, not only the CI `test` job's own model.
- Ready, metrics and prediction agree on the loaded model ID; invalid
  requests return 422; unavailable/incompatible models fail closed (503).
- Container builds using pinned dependencies; trains with mounted data;
  serves as non-root with read-only root filesystem and artifact mount.
- Actual loopback HTTP smoke passes before and after failure/recovery
  with matching model ID. Tests also simulate switching and rolling back
  an artifact between process instances.
- Record CI evidence, source commit, version and digest before promotion.
  Stop once these gates pass; no registry, orchestration platform,
  retraining scheduler or new model unless a concrete need is demonstrated.

Production remains out of scope: no authentication, sensitive-text
redaction, calibrated decision coverage, independent temporal validation,
production security review, or operational SLA has been established.
The routing escalation threshold was raised from 0.35 to 0.54 on 2026-12-22,
and to 0.71 with the version 2.0.0 model. Inputs with fewer than 5 known words are
also escalated. See the
[reliability assessment](reliability_assessment.md).
