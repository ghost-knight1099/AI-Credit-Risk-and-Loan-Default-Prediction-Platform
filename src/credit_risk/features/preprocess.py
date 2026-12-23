from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.data.validate import AMOUNT_FIELDS, STATUS_CODES, STATUS_FIELDS


def make_preprocessor():
    return ColumnTransformer(
        [
            ("amount", StandardScaler(), list(AMOUNT_FIELDS)),
            ("status", OneHotEncoder(categories=[STATUS_CODES] * len(STATUS_FIELDS)), list(STATUS_FIELDS)),
        ]
    )
