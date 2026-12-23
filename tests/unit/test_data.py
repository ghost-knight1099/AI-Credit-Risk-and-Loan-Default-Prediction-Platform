import numpy as np
import pandas as pd
import pytest

from credit_risk.data.split import split
from credit_risk.data.validate import (
    DEMOGRAPHICS,
    FEATURES,
    SOURCE_MAPPING,
    TARGET,
    model_features,
    validate_source,
)
from credit_risk.features.preprocess import make_preprocessor


def test_split_and_features():
    source = pd.DataFrame({name: [100] * 100 for name in SOURCE_MAPPING})
    source[[key for key, value in SOURCE_MAPPING.items() if value.startswith("repayment_status")]] = -2
    source["ID"] = range(100)
    source[TARGET] = [0, 1] * 50
    source[list(DEMOGRAPHICS)] = 1
    assert validate_source(source)["rows"] == 100
    partitions = split(source)
    assert [len(partition) for partition in partitions] == [60, 20, 20]
    assert [partition.index.tolist() for partition in partitions] == [
        partition.index.tolist() for partition in split(source)
    ]
    for partition in partitions:
        assert partition[TARGET].mean() == 0.5
    train, _, test = partitions
    assert set(train.index).isdisjoint(test.index)
    assert tuple(model_features(train)) == FEATURES
    result = make_preprocessor().fit(model_features(train)).transform(model_features(test))
    assert result.shape == (20, 85)
    source.loc[0, "PAY_0"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_source(source)
