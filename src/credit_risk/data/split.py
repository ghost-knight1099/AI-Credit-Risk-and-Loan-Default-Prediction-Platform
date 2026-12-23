from sklearn.model_selection import train_test_split

from credit_risk.config import SEED
from credit_risk.data.validate import TARGET


def split(frame, seed=SEED):
    train, holdout = train_test_split(frame, test_size=0.4, stratify=frame[TARGET], random_state=seed)
    validation, test = train_test_split(holdout, test_size=0.5, stratify=holdout[TARGET], random_state=seed)
    return train, validation, test
