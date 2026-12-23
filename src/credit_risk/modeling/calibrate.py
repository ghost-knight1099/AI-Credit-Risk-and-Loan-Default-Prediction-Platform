import numpy as np
from sklearn.linear_model import LogisticRegression


def logit_column(probability):
    pd = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(pd / (1 - pd)).reshape(-1, 1)


def fit_sigmoid(probability, targets):
    return LogisticRegression().fit(logit_column(probability), targets)


def apply_calibration(probability, calibrator):
    if calibrator is None:
        return probability
    return calibrator.predict_proba(logit_column(probability))[:, 1]
