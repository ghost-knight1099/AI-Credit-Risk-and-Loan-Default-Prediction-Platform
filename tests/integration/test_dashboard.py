from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.client import APIError, RiskAPI


def test_dashboard_api_errors():
    def response(request):
        assert request.url.path == "/api/v1/explain"
        return httpx.Response(422)

    api = RiskAPI("http://local", httpx.MockTransport(response))
    with pytest.raises(APIError, match="Check the form"):
        api.request("POST", "/api/v1/explain", {"credit_limit": -1})


def test_dashboard_form(monkeypatch):
    from credit_risk.api.schemas import Applicant

    calls = []

    def request(self, method, path, payload=None):
        calls.append(path)
        if path == "/ready":
            return {"status": "ready"}
        if path == "/api/v1/model":
            return {
                "model_version": "fixture",
                "selected_model": "fixture",
                "feature_schema": Applicant.model_json_schema(),
                "evaluation": {},
            }
        Applicant.model_validate(payload)
        return {
            "prediction_id": "fixture",
            "probability_of_default": 0.23,
            "risk_band": "MEDIUM",
            "explanation_status": "unavailable",
        }

    monkeypatch.setattr(RiskAPI, "request", request)
    app = AppTest.from_file(Path("dashboard/app.py").resolve()).run()
    assert not app.exception
    app.button[0].click().run()
    assert app.number_input(key="credit_limit").value == 100_000
    app.button[1].click().run()
    assert not app.exception
    assert app.metric[0].value == "23.00%"
    assert calls[-1] == "/api/v1/explain"
