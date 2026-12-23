import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.main import MAX_BODY, create_app
from credit_risk.data.validate import FEATURES
from credit_risk.db.session import MemoryAudit
from credit_risk.inference.risk_bands import risk_band
from tests.integration.test_training import fixture_artifact  # noqa: F401

SAMPLE = json.loads(Path("examples/applicant.json").read_text(encoding="utf-8"))


def test_boundaries():
    assert [risk_band(value) for value in (0, 0.099, 0.10, 0.249, 0.25, 1)] == [
        "LOW",
        "LOW",
        "MEDIUM",
        "MEDIUM",
        "HIGH",
        "HIGH",
    ]
    with pytest.raises(ValueError):
        risk_band(float("nan"))


def test_api(fixture_artifact):  # noqa: F811
    path, metadata, _ = fixture_artifact
    audit = MemoryAudit()
    with TestClient(create_app(path, audit)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        assert client.get("/api/v1/model").json()["model_version"] == metadata["model_version"]
        result = client.post("/api/v1/predict", json=SAMPLE)
        assert result.status_code == 200
        assert result.headers["x-request-id"]
        assert audit.entries[0]["prediction_id"] == result.json()["prediction_id"]
        assert set(audit.entries[0]).isdisjoint(FEATURES)
        assert 0 <= result.json()["probability_of_default"] <= 1
        explanation = client.post("/api/v1/explain", json=SAMPLE).json()
        assert explanation["explanation_status"] == "available"
        assert all(factor["feature"] in FEATURES for factor in explanation["top_factors"])
        assert client.post("/api/v1/predict", json={}).status_code == 422
        assert client.post("/api/v1/predict", json=SAMPLE | {"repayment_status_1": 10}).status_code == 422
        assert client.post("/api/v1/predict", json=SAMPLE | {"credit_limit": "private"}).status_code == 422
        assert client.post("/api/v1/predict", content=" " * (MAX_BODY + 1)).status_code == 413


def test_unavailable(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/api/v1/predict", json=SAMPLE).status_code == 503
