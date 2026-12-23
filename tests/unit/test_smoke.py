from credit_risk.config import HORIZON, SEED


def test_project_defaults():
    assert (HORIZON, SEED) == ("next month", 42)
