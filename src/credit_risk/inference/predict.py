import json
import logging
import re

import joblib
import pandas as pd
import sklearn

from credit_risk.config import ARTIFACT_FORMAT, DISCLAIMER, HORIZON
from credit_risk.data.validate import FEATURES
from credit_risk.inference.risk_bands import risk_band
from credit_risk.modeling.calibrate import apply_calibration
from credit_risk.modeling.explain import signed_factors

logger = logging.getLogger(__name__)


class Predictor:
    def __init__(self, directory):
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        version = metadata["model_version"]
        if (
            metadata["format"] != ARTIFACT_FORMAT
            or tuple(metadata["features"]) != FEATURES
            or metadata["scikit_learn"] != sklearn.__version__
            or metadata["prediction_horizon"] != HORIZON
            or not re.fullmatch(r"local-v1-[a-f0-9]{12}", version)
        ):
            raise ValueError("Incompatible artifact metadata")
        self.bundle = joblib.load(directory / f"{version}.joblib")
        if tuple(self.bundle["pipeline"].feature_names_in_) != FEATURES:
            raise ValueError("Incompatible model input schema")
        self.metadata = metadata

    def predict(self, applicant, prediction_id, explain=False, bands=(0.10, 0.25)):
        row = pd.DataFrame([applicant], columns=list(FEATURES))
        raw = self.bundle["pipeline"].predict_proba(row)[:, 1]
        pd_value = float(apply_calibration(raw, self.bundle["calibrator"])[0])
        status = "unavailable" if explain else "not_requested"
        factors = []
        if explain:
            try:
                factors = signed_factors(self.bundle, row)
                if factors:
                    status = "available"
            except Exception as error:
                logger.warning("explanation_unavailable error_type=%s", type(error).__name__)
        return {
            "prediction_id": prediction_id,
            "model_version": self.metadata["model_version"],
            "probability_of_default": pd_value,
            "risk_band": risk_band(pd_value, *bands),
            "prediction_horizon": HORIZON,
            "explanation_status": status,
            "top_factors": factors,
            "disclaimer": DISCLAIMER,
        }
