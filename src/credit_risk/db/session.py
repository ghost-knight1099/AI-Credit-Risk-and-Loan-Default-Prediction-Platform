import os
from collections import deque
from uuid import UUID

from sqlalchemy import create_engine, select
from sqlalchemy.engine import make_url

from credit_risk.db.models import prediction_audit


class SQLAudit:
    def __init__(self, url):
        driver = make_url(url).drivername
        options = {"connect_args": {"connect_timeout": 3}} if driver == "postgresql+psycopg" else {}
        self.engine = create_engine(url, pool_pre_ping=True, hide_parameters=True, **options)

    def check(self):
        with self.engine.connect() as connection:
            connection.execute(select(prediction_audit).limit(0))

    def record(self, entry):
        with self.engine.begin() as connection:
            connection.execute(
                prediction_audit.insert(), entry | {"prediction_id": UUID(entry["prediction_id"])}
            )

    def close(self):
        self.engine.dispose()


class MemoryAudit:
    """Bounded volatile storage for explicit demo and test mode."""

    def __init__(self):
        self.entries = deque(maxlen=1000)

    def check(self):
        return None

    def record(self, entry):
        self.entries.append(entry.copy())

    def close(self):
        return None


def audit_url():
    backend = os.getenv("AUDIT_BACKEND", "postgres")
    url = os.getenv("DATABASE_URL", "")
    driver = make_url(url).drivername
    if (backend, driver) not in {("postgres", "postgresql+psycopg"), ("sqlite", "sqlite")}:
        raise ValueError("DATABASE_URL driver does not match AUDIT_BACKEND")
    if backend == "sqlite" and make_url(url).database in (None, "", ":memory:"):
        raise ValueError("Use a persistent SQLite file or set AUDIT_BACKEND=memory")
    return url


def configured_audit():
    if os.getenv("AUDIT_BACKEND") == "memory":
        return MemoryAudit()
    return SQLAudit(audit_url())
