import numpy as np
import pandas as pd
import pytest

from credit_risk.data.validate import DEMOGRAPHICS, SOURCE_MAPPING, TARGET
from credit_risk.modeling.train import fit_candidates, save_artifact


@pytest.fixture
def fixture_artifact(tmp_path):
    rng = np.random.default_rng(42)
    source = pd.DataFrame(
        {
            name: rng.integers(-2, 5, 240)
            if value.startswith("repayment_status")
            else rng.integers(1, 500, 240)
            for name, value in SOURCE_MAPPING.items()
        }
    )
    source["ID"] = range(len(source))
    source[TARGET] = ((source["PAY_0"] > 1) ^ (rng.random(len(source)) < 0.15)).astype(int)
    source[list(DEMOGRAPHICS)] = 1
    config = {"seed": 42, "threshold": 0.25, "forest_trees": 8, "forest_max_depth": 4}
    bundle, metadata, _, scores = fit_candidates(source, config, "fixture", "synthetic-test")
    save_artifact(bundle, metadata, tmp_path)
    return tmp_path, metadata, scores


def test_synthetic_artifact(fixture_artifact):
    path, metadata, scores = fixture_artifact
    assert metadata["dataset_kind"] == "synthetic-test"
    assert metadata["split_rows"] == [144, 48, 48]
    assert (path / "metadata.json").is_file()
    for probability in scores.values():
        assert np.all((probability >= 0) & (probability <= 1))
