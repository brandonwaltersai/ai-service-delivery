# Service lifecycle qualification

Local reference service only; no production authorization. Preserve existing classifier and API.

## Release procedure
1. Record source commit, Python version, resolved dependencies (pip freeze), training data SHA-256 and training command.
2. Train into a fresh named Docker volume, never overwrite a serving release. Record model and evaluation JSON SHA-256 together with the environment and data hashes. Store this release record outside the volume under trusted operator control.
3. Verify both hashes against the release record before serving. Joblib is executable input; hashes do not establish trust unless the record is independently trusted. Never load user-supplied artifacts.
4. Mount the selected volume read-only; bind to localhost. Check /health, /ready, /predict and /metrics. Retain previous volume and image for rollback. Stop the new container and restart the previous verified pair if checks fail.
5. Do not treat /metrics as live telemetry or the .35 threshold as calibrated.

## Finite gates
- Existing nine regression tests plus unfitted artifact rejection pass.
- Record actual training split and macro F1 from CI, compare historical values without claiming independent holdout.
- Build image, train fresh volume, verify nonroot serving, readiness, prediction and missing-artifact rejection. Retain logs.
- Capture resolved dependencies and artifact hashes; dependency lock and automated manifest verification remain outstanding until verified.
- No production deployment, new model family, distributed infrastructure or new service.

Historical README describes 12,798 rows as training set; training code uses 80/20 split. Confirm actual counts before correcting documentation.
