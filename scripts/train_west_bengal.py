"""Fit and export every supported contract scenario from the West Bengal replication data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    path = Path("112672-V1/Publication-Data-and-Do-Files/Grace-Period-Data.dta")
    fields = ["sec_loanamount", "sec_treat"]
    data = pd.read_stata(path, convert_categoricals=False)
    x = data[fields]
    y = data["Late_Days_364"]
    groups = data["sec_group_name"]
    assert x.notna().all().all() and set(y) == {0, 1} and groups.notna().all()
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(x, y, groups))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(x.iloc[train], y.iloc[train])
    scores = model.predict_proba(x.iloc[test])[:, 1]
    grid = x.drop_duplicates().sort_values(fields).copy()
    grid["probability"] = model.predict_proba(grid)[:, 1]
    report = {
        "source": "https://doi.org/10.3886/E112672V1",
        "attribution": (
            "Field, Pande, Papp and Rigol (2013). Copyright American Economic Association. CC BY 4.0."
        ),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "target": "Late_Days_364: unpaid eight weeks after the contractual due date",
        "train_rows": len(train),
        "test_rows": len(test),
        "test_groups": groups.iloc[test].nunique(),
        "test_defaults": int(y.iloc[test].sum()),
        "roc_auc": roc_auc_score(y.iloc[test], scores),
        "brier": brier_score_loss(y.iloc[test], scores),
        "baseline_brier": brier_score_loss(y.iloc[test], np.full(len(test), y.iloc[train].mean())),
        "scenarios": grid.to_dict("records"),
    }
    Path("dashboard/west_bengal.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({k: v for k, v in report.items() if k != "scenarios"})


if __name__ == "__main__":
    main()
