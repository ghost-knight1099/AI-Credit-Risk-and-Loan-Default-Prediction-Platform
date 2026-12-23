import numpy as np
import pandas as pd

TARGET = "default payment next month"
DEMOGRAPHICS = ("SEX", "EDUCATION", "MARRIAGE", "AGE")
STATUS_CODES = tuple(range(-2, 10))
SOURCE_MAPPING = {"LIMIT_BAL": "credit_limit"}
for month, payment in enumerate(("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"), 1):
    SOURCE_MAPPING[payment] = f"repayment_status_{month}"
    SOURCE_MAPPING[f"BILL_AMT{month}"] = f"bill_amount_{month}"
    SOURCE_MAPPING[f"PAY_AMT{month}"] = f"payment_amount_{month}"

FEATURES = tuple(SOURCE_MAPPING.values())
STATUS_FIELDS = tuple(field for field in FEATURES if field.startswith("repayment_status"))
AMOUNT_FIELDS = tuple(field for field in FEATURES if field not in STATUS_FIELDS)
LIMIT = 1_000_000_000


def validate_source(frame: pd.DataFrame) -> dict:
    expected = {"ID", TARGET, *DEMOGRAPHICS, *SOURCE_MAPPING}
    if set(frame.columns) != expected or frame.columns.has_duplicates:
        raise ValueError("Unexpected UCI columns")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not (values == np.floor(values)).all():
        raise ValueError("Source values must be finite integers")
    if frame["ID"].duplicated().any():
        raise ValueError("Duplicated source IDs")
    if set(frame[TARGET]) != {0, 1}:
        raise ValueError("Target must contain both binary classes")
    features = model_features(frame)
    for field in STATUS_FIELDS:
        if not features[field].isin(STATUS_CODES).all():
            raise ValueError(f"Unexpected code in {field}")
    for field in AMOUNT_FIELDS:
        minimum = -LIMIT if field.startswith("bill_amount") else int(field == "credit_limit")
        if not features[field].between(minimum, LIMIT).all():
            raise ValueError(f"Out-of-range amount in {field}")
    return {
        "rows": len(frame),
        "default_count": int(frame[TARGET].sum()),
        "prevalence": float(frame[TARGET].mean()),
        "duplicates_excluding_id": int(frame.drop(columns="ID").duplicated().sum()),
        "duplicate_feature_rows": int(features.duplicated().sum()),
        "missing_cells": int(frame.isna().sum().sum()),
        "feature_ranges": {
            field: {"min": int(features[field].min()), "max": int(features[field].max())}
            for field in FEATURES
        },
        "repayment_code_counts": {
            field: {
                int(code): int(count) for code, count in features[field].value_counts().sort_index().items()
            }
            for field in STATUS_FIELDS
        },
    }


def model_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(SOURCE_MAPPING)].rename(columns=SOURCE_MAPPING)
