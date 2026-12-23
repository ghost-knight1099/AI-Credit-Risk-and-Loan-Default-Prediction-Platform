import json
import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.exc import IntegrityError

from credit_risk.api.main import create_app
from credit_risk.db.models import prediction_audit
from credit_risk.db.session import SQLAudit
from tests.integration.test_training import fixture_artifact  # noqa: F401


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_migrated_audit(fixture_artifact, tmp_path, monkeypatch, backend):  # noqa: F811
    path, _, _ = fixture_artifact
    if backend == "postgres":
        url = os.getenv("TEST_POSTGRES_URL")
        if not url:
            pytest.skip("Set TEST_POSTGRES_URL to a disposable PostgreSQL database")
    else:
        url = f"sqlite:///{(tmp_path / 'audit.sqlite3').as_posix()}"
    monkeypatch.setenv("AUDIT_BACKEND", backend)
    monkeypatch.setenv("DATABASE_URL", url)
    config = Config("alembic.ini")
    engine = create_engine(url, hide_parameters=True)
    command.upgrade(config, "head")
    repository = SQLAudit(url)
    try:
        sample = json.loads(Path("examples/applicant.json").read_text(encoding="utf-8"))
        with TestClient(create_app(path, repository)) as client:
            assert client.get("/ready").status_code == 200
            result = client.post("/api/v1/predict", json=sample)
            assert result.status_code == 200
            with engine.connect() as connection:
                entry = connection.execute(select(prediction_audit)).mappings().one()
                assert str(entry["prediction_id"]) == result.json()["prediction_id"]
                with pytest.raises(IntegrityError):
                    connection.execute(prediction_audit.update().values(probability_of_default=1.01))
            command.downgrade(config, "base")
            assert not inspect(engine).has_table("prediction_audit")
            assert client.get("/ready").status_code == 503
            assert client.post("/api/v1/predict", json=sample).status_code == 503
    finally:
        repository.close()
        command.downgrade(config, "base")
        engine.dispose()
