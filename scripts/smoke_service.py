"""Exercise a running local HTTP service; no test-client or mock inference."""
import argparse
import json
import statistics
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


# Regression floor on the existing evaluation split, not a production accuracy
# guarantee. Applied to the artifact actually being served.
MACRO_F1_FLOOR = 0.75


def request(base, path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)


def smoke(base, unavailable=False, expected_id=None, requests=20):
    for _ in range(30):
        try:
            status, _ = request(base, "/health")
            if status == 200:
                break
        # A container port may be published before uvicorn accepts requests.
        except OSError:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("Service did not start within 30 attempts")

    if unavailable:
        for path, payload in (("/ready", None), ("/metrics", None),
                              ("/predict", {"narrative": "mortgage payment"})):
            assert request(base, path, payload)[0] == 503, path
        print("Unavailable model: liveness 200; readiness, metrics, prediction 503")
        return

    status, ready = request(base, "/ready")
    assert status == 200
    model_id = ready["model_id"]
    assert expected_id is None or expected_id == model_id
    status, metrics = request(base, "/metrics")
    assert status == 200 and metrics["model_id"] == model_id
    assert metrics["n_classes"] == 9 and metrics["model_macro_f1"] > metrics["baseline_macro_f1"]
    if metrics["model_macro_f1"] < MACRO_F1_FLOOR:
        raise RuntimeError(f"Release gate failed: macro F1 {metrics['model_macro_f1']} "
                           f"is below {MACRO_F1_FLOOR} for model {model_id}")
    cases = [
        ("My mortgage servicer is refusing to apply my monthly payment correctly and is threatening foreclosure.", "Mortgage"),
        ("There is incorrect information on my credit report that does not belong to me and the bureau won't remove it.", "Credit reporting"),
    ]
    latencies = []
    for i in range(requests):
        narrative, label = cases[i % len(cases)]
        start = time.perf_counter()
        status, response = request(base, "/predict", {"narrative": narrative, "top_k": 3})
        latencies.append((time.perf_counter() - start) * 1000)
        assert status == 200 and response["predicted_label"] == label
        assert response["model_id"] == model_id and len(response["top_k"]) == 3
    assert request(base, "/predict", {"narrative": " "})[0] == 422
    print(json.dumps({"model_id": model_id, "requests": requests, "successful": requests,
                      "median_ms": round(statistics.median(latencies), 3),
                      "max_ms": round(max(latencies), 3),
                      "model_macro_f1": metrics["model_macro_f1"],
                      "macro_f1_floor": MACRO_F1_FLOOR,
                      "dataset_sha256": metrics["dataset_sha256"],
                      "sklearn_version": metrics["sklearn_version"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--unavailable", action="store_true")
    parser.add_argument("--expected-id")
    parser.add_argument("--requests", type=int, default=20)
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be positive")
    smoke(args.base, args.unavailable, args.expected_id, args.requests)
