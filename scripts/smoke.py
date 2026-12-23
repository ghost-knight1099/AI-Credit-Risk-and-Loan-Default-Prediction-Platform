"""Check the running service with the checked-in example payload."""

import argparse
import json
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--dashboard", default="http://127.0.0.1:8501")
    args = parser.parse_args()
    sample = json.loads(Path("examples/applicant.json").read_text(encoding="utf-8"))
    with httpx.Client(timeout=45) as client:
        client.get(args.api + "/health").raise_for_status()
        client.get(args.api + "/ready").raise_for_status()
        model = client.get(args.api + "/api/v1/model").raise_for_status().json()
        response = client.post(args.api + "/api/v1/explain", json=sample).raise_for_status()
        prediction = response.json()
        if prediction["model_version"] != model["model_version"] or not response.headers["x-request-id"]:
            raise RuntimeError("Prediction metadata does not match the running model")
        if prediction["explanation_status"] != "available":
            raise RuntimeError("Expected a model explanation")
        invalid = client.post(args.api + "/api/v1/predict", json={})
        if invalid.status_code != 422:
            raise RuntimeError(f"Invalid input returned HTTP {invalid.status_code}")
        client.get(args.dashboard + "/_stcore/health").raise_for_status()
    print(json.dumps(prediction, indent=2))


if __name__ == "__main__":
    main()
