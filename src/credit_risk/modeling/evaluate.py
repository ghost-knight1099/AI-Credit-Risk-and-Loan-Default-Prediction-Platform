import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metrics(y, pd, threshold):
    label = pd >= threshold
    return {
        "prevalence": float(np.mean(y)),
        "roc_auc": roc_auc_score(y, pd),
        "pr_auc_average_precision": average_precision_score(y, pd),
        "brier": brier_score_loss(y, pd),
        "log_loss": log_loss(y, pd),
        "precision": precision_score(y, label, zero_division=0),
        "recall": recall_score(y, label, zero_division=0),
        "f1": f1_score(y, label, zero_division=0),
        "confusion_matrix": confusion_matrix(y, label, labels=[0, 1]).tolist(),
    }


def subgroup_metrics(frame, y, pd, threshold):
    groups = frame[["SEX", "EDUCATION", "MARRIAGE"]].astype(str).copy()
    groups["AGE"] = frame["AGE"].floordiv(10).mul(10).astype(str)
    report = {}
    for attribute in groups:
        report[attribute] = {}
        for group in sorted(groups[attribute].unique()):
            mask = groups[attribute].eq(group).to_numpy()
            truth = y[mask]
            scores = pd[mask]
            negatives = truth == 0
            positives = truth == 1
            report[attribute][group] = {
                "n": len(truth),
                "positives": int(positives.sum()),
                "negatives": int(negatives.sum()),
                "recall": float(np.mean(scores[positives] >= threshold)) if positives.sum() >= 20 else None,
                "false_positive_rate": (
                    float(np.mean(scores[negatives] >= threshold)) if negatives.sum() >= 20 else None
                ),
                "mean_pd": float(np.mean(scores)) if len(truth) >= 30 else None,
                "prevalence": float(np.mean(truth)) if len(truth) >= 30 else None,
            }
    return report
