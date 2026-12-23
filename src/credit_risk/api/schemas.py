from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from credit_risk.data.validate import FEATURES, LIMIT, STATUS_CODES, STATUS_FIELDS

FIELDS = {}
for feature in FEATURES:
    if feature in STATUS_FIELDS:
        FIELDS[feature] = (
            Annotated[int, Field(strict=True), Field(ge=min(STATUS_CODES), le=max(STATUS_CODES))],
            Field(description="UCI repayment code. Month 1 is most recent."),
        )
    else:
        minimum = -LIMIT if feature.startswith("bill_amount") else int(feature == "credit_limit")
        FIELDS[feature] = (
            Annotated[
                float,
                Field(ge=minimum, le=LIMIT, allow_inf_nan=False, strict=True),
            ],
            Field(description="Amount in New Taiwan dollars. Month 1 is most recent."),
        )

Applicant = create_model("Applicant", __config__=ConfigDict(extra="forbid"), **FIELDS)


class Factor(BaseModel):
    feature: str
    contribution: float
    unit: Literal["log_odds", "raw_probability"]


class Prediction(BaseModel):
    prediction_id: str
    model_version: str
    probability_of_default: float
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    prediction_horizon: str
    explanation_status: Literal["available", "not_requested", "unavailable"]
    top_factors: list[Factor]
    disclaimer: str
