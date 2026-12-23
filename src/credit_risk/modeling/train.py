import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import matplotlib
import sklearn
import yaml
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline

from credit_risk.config import ARTIFACT_FORMAT, HORIZON
from credit_risk.data.ingest import SHA256, read_archive
from credit_risk.data.split import split
from credit_risk.data.validate import FEATURES, TARGET, model_features, validate_source
from credit_risk.features.preprocess import make_preprocessor
from credit_risk.modeling.calibrate import apply_calibration, fit_sigmoid
from credit_risk.modeling.evaluate import metrics, subgroup_metrics


def fit_candidates(frame, config, fingerprint, dataset_kind):
    validate_source(frame)
    train, validation, test = split(frame, config["seed"])
    y_train, y_validation, y_test = (part[TARGET].to_numpy() for part in (train, validation, test))
    x_train, x_validation, x_test = (model_features(part) for part in (train, validation, test))
    candidates = {
        "logistic": LogisticRegression(max_iter=500),
        "forest": RandomForestClassifier(
            n_estimators=config["forest_trees"],
            max_depth=config["forest_max_depth"],
            random_state=config["seed"],
            n_jobs=config.get("forest_jobs", 1),
            min_samples_leaf=10,
        ),
    }
    results = {}
    options = {}
    for name, estimator in candidates.items():
        pipeline = make_pipeline(make_preprocessor(), estimator).fit(x_train, y_train)
        raw = pipeline.predict_proba(x_validation)[:, 1]
        sigmoid = fit_sigmoid(raw, y_validation)
        variants = {
            "raw": brier_score_loss(y_validation, raw),
            "sigmoid": brier_score_loss(y_validation, apply_calibration(raw, sigmoid)),
        }
        variant = min(variants, key=variants.get)
        calibrator = sigmoid if variant == "sigmoid" else None
        options[name] = (pipeline, calibrator)
        results[name] = {"validation_brier": variants, "probability_variant": variant}

    selected = min(results, key=lambda name: min(results[name]["validation_brier"].values()))
    evaluation = {}
    test_scores = {}
    for name, (pipeline, calibrator) in options.items():
        pd = apply_calibration(pipeline.predict_proba(x_test)[:, 1], calibrator)
        evaluation[name] = results[name] | {"test": metrics(y_test, pd, config["threshold"])}
        test_scores[name] = pd

    pipeline, calibrator = options[selected]
    parameters = json.dumps(config, sort_keys=True)
    identity = f"{ARTIFACT_FORMAT}|{fingerprint}|{sklearn.__version__}|{parameters}"
    version = f"local-v1-{hashlib.sha256(identity.encode()).hexdigest()[:12]}"
    metadata = {
        "format": ARTIFACT_FORMAT,
        "model_version": version,
        "features": list(FEATURES),
        "prediction_horizon": HORIZON,
        "dataset_kind": dataset_kind,
        "dataset_sha256": fingerprint,
        "scikit_learn": sklearn.__version__,
        "config": config,
        "selected_model": selected,
        "evaluation": evaluation,
        "split_rows": [len(part) for part in (train, validation, test)],
        "subgroups": subgroup_metrics(test, y_test, test_scores[selected], config["threshold"]),
    }
    bundle = {"pipeline": pipeline, "calibrator": calibrator}
    return bundle, metadata, y_test, test_scores


def save_artifact(bundle, metadata, directory):
    directory.mkdir(parents=True, exist_ok=True)
    model_file = directory / f"{metadata['model_version']}.joblib"
    temporary = model_file.with_suffix(".tmp")
    joblib.dump(bundle, temporary, compress=3)
    os.replace(temporary, model_file)
    metadata_file = directory / "metadata.json"
    temporary = metadata_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, metadata_file)


def save_report(metadata, y_test, scores, directory):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    fig, axis = plt.subplots()
    axis.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for name, pd in scores.items():
        observed, predicted = calibration_curve(y_test, pd, n_bins=10, strategy="quantile")
        axis.plot(predicted, observed, marker="o", label=name)
    axis.set(
        xlabel="Mean predicted probability", ylabel="Observed default rate", title="UCI held-out calibration"
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(directory / "calibration.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/training.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    frame = read_archive(Path(config["archive"]))
    bundle, metadata, y_test, scores = fit_candidates(frame, config, SHA256, "uci-350")
    save_artifact(bundle, metadata, Path(config["output"]))
    save_report(metadata, y_test, scores, Path(config["report"]))
    print(f"Selected {metadata['selected_model']}. Version {metadata['model_version']}.")
    print(json.dumps(metadata["evaluation"], indent=2))


if __name__ == "__main__":
    main()
