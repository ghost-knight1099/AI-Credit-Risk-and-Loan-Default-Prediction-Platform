import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from credit_risk.data.validate import AMOUNT_FIELDS, STATUS_CODES, STATUS_FIELDS


def signed_factors(bundle, row):
    preprocessor, estimator = [step for _, step in bundle["pipeline"].steps]
    x = preprocessor.transform(row)
    encoded = x.toarray() if hasattr(x, "toarray") else x
    if isinstance(estimator, LogisticRegression):
        # Exact additive decomposition of the raw logit around a fixed reference.
        reference = np.zeros(encoded.shape[1])
        values = (encoded[0] - reference) * estimator.coef_[0]
        unit = "log_odds"
    elif isinstance(estimator, RandomForestClassifier):
        import shap

        result = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")
        values = result.shap_values(encoded, check_additivity=True)[0, :, 1]
        unit = "raw_probability"
    else:
        return []
    if len(values) != len(AMOUNT_FIELDS) + len(STATUS_CODES) * len(STATUS_FIELDS):
        raise ValueError("Unexpected transformed feature dimension")
    contributions = dict(zip(AMOUNT_FIELDS, values[: len(AMOUNT_FIELDS)], strict=True))
    status_values = values[len(AMOUNT_FIELDS) :].reshape(len(STATUS_FIELDS), len(STATUS_CODES))
    contributions.update(zip(STATUS_FIELDS, status_values.sum(axis=1), strict=True))
    return [
        {"feature": feature, "contribution": float(value), "unit": unit}
        for feature, value in sorted(contributions.items(), key=lambda item: -abs(item[1]))[:5]
    ]
