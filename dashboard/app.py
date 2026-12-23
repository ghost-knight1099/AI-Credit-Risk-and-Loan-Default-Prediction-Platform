import json
import os
from pathlib import Path

import streamlit as st

from credit_risk.data.validate import FEATURES, STATUS_CODES, STATUS_FIELDS
from dashboard.client import APIError, RiskAPI

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples" / "applicant.json"

st.set_page_config(page_title="Credit Card Default Risk", layout="wide")
product = st.sidebar.radio(
    "Product",
    [
        "Taiwan credit cards",
        "West Bengal microfinance",
        "India vehicle loans",
        "India personal loans",
        "India credit cards",
        "India business loans",
    ],
)
if product == "West Bengal microfinance":
    report = json.loads(Path(__file__).with_name("west_bengal.json").read_text(encoding="utf-8"))
    st.title("West Bengal microfinance default risk")
    st.caption("Historical study cohort · Educational estimate")
    rows = report["scenarios"]
    amount = st.selectbox("Original loan principal (₹)", sorted({r["sec_loanamount"] for r in rows}))
    contracts = {r["sec_treat"]: r["probability"] for r in rows if r["sec_loanamount"] == amount}
    st.subheader("Estimated default risk")
    st.caption("Probability the loan is still unpaid eight weeks after its contractual due date.")
    regular, grace = st.columns(2)
    for column, code, label in [(regular, 0, "Regular schedule"), (grace, 1, "Two-month grace period")]:
        column.metric(label, f"{contracts[code]:.2%}" if code in contracts else "Unavailable")

    if len(contracts) == 2:
        difference = (contracts[1] - contracts[0]) * 100
        st.metric("Difference (grace period minus regular)", f"{difference:+.2f} percentage points")
        st.write(
            "In this historical study, more loans in the grace-period group remained unpaid. "
            "The model learned that pattern, so it gives a higher estimate for the same principal "
            "when repayments start later. Individual borrowers may have different outcomes."
        )
    else:
        st.info("The study recorded only one schedule at this principal, so the difference is unavailable.")
    st.caption(
        f"Held-out lending groups: {report['test_groups']} · Loans: {report['test_rows']} · "
        f"Defaults: {report['test_defaults']} · ROC-AUC: {report['roc_auc']:.3f} · "
        f"Brier: {report['brier']:.4f} · Constant baseline: {report['baseline_brier']:.4f}"
    )
    st.caption(report["attribution"])
    st.markdown(
        "[Replication data](https://doi.org/10.3886/E112672V1) · "
        "[Data licence](https://creativecommons.org/licenses/by/4.0/)"
    )
    st.stop()
if product == "India vehicle loans":
    st.title("Indian vehicle loans")
    st.caption("Vehicle finance · Indian rupees")
    st.info("First-EMI default estimates are pending a dataset with verified training permissions.")
    cost = st.number_input("Vehicle cost (₹)", min_value=1, value=800_000, step=1_000)
    financed = st.number_input("Loan amount (₹)", min_value=0, value=600_000, step=1_000)
    st.metric("Loan-to-value ratio", f"{financed / cost:.1%}")
    if financed <= cost:
        st.metric("Amount funded by buyer", f"₹{cost - financed:,}")
    st.stop()
if product == "India credit cards":
    st.title("Indian credit cards")
    st.info("Rupee scenario only. The recent CC0 card dataset contains simulated outcomes.")
    limit = st.number_input("Credit limit (₹)", min_value=1, value=100_000)
    balance = st.number_input("Outstanding balance (₹)", min_value=0, value=30_000)
    st.metric("Credit utilisation", f"{balance / limit:.1%}")
    st.stop()
if product in ("India personal loans", "India business loans"):
    st.title(product.replace("India ", "Indian "))
    st.info("Repayment scenario only. Default estimates require licensed loan-level outcome data.")
    amount = st.number_input("Loan principal (₹)", min_value=1, value=500_000)
    rate = st.number_input("Fixed annual interest (%)", min_value=0.0, max_value=100.0, value=12.0)
    months = st.number_input("Term (months)", min_value=1, max_value=600, value=36)
    monthly = rate / 1200
    import math

    emi = amount / months if monthly == 0 else amount * monthly / -math.expm1(-months * math.log1p(monthly))
    st.metric("Monthly instalment", f"₹{emi:,.2f}")
    st.caption("Equal end-of-month payments on a reducing balance, excluding fees.")
    st.stop()
st.title("Credit Card Default Risk")
st.caption("Next-month default · Historical UCI Taiwan cohort · Educational use only")
st.warning("Do not enter personal data or use this estimate to make lending decisions.")

api = RiskAPI(os.getenv("API_URL", "http://127.0.0.1:8000"))
try:
    api.request("GET", "/ready")
    model = api.request("GET", "/api/v1/model")
except APIError as error:
    st.error(str(error))
    st.stop()

st.caption(f"Model ready · {model['model_version']} · {model['selected_model']}")
assessment, performance = st.tabs(["Applicant assessment", "Held-out performance"])
with assessment:
    if st.button("Load sample applicant"):
        sample = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
        for name, value in sample.items():
            st.session_state[name] = value if name in STATUS_FIELDS else float(value)
        st.session_state.pop("prediction", None)
    inputs, results = st.columns([3, 2], gap="large")
    with inputs:
        st.caption("Amounts in NT$. Month 1 is most recent. Repayment codes −2 and 0 are source categories.")
        properties = model["feature_schema"]["properties"]
        with st.form("applicant"):
            values = {}
            for index, name in enumerate(FEATURES):
                if index == 1:
                    columns = st.columns(3)
                label = name.replace("_", " ").capitalize()
                column = st if index == 0 else columns[(index - 1) % len(columns)]
                if name in STATUS_FIELDS:
                    values[name] = column.selectbox(label, STATUS_CODES, index=2, key=name)
                else:
                    minimum = float(properties[name]["minimum"])
                    maximum = float(properties[name]["maximum"])
                    values[name] = column.number_input(
                        label, min_value=minimum, max_value=maximum, value=max(0.0, minimum), key=name
                    )
            submitted = st.form_submit_button("Estimate default probability", type="primary")
        if submitted:
            st.session_state.pop("prediction", None)
            try:
                with st.spinner("Estimating risk…"):
                    st.session_state["prediction"] = api.request("POST", "/api/v1/explain", values)
            except APIError as error:
                st.error(str(error))
    with results:
        st.subheader("Assessment result")
        prediction = st.session_state.get("prediction")
        if prediction:
            st.metric("Next-month default probability", f"{prediction['probability_of_default']:.2%}")
            st.metric("Illustrative risk band", prediction["risk_band"])
            st.caption(f"Prediction ID {prediction['prediction_id']}")
            if prediction["explanation_status"] == "available":
                st.subheader("Largest signed contributions")
                st.dataframe(prediction["top_factors"], hide_index=True)
                st.caption(
                    "Contributions explain the raw score before calibration and carry no causal meaning."
                )
            else:
                st.info("Feature contributions are unavailable for this prediction.")
        else:
            st.caption("Submit the form to view the default estimate and contributing features.")

with performance:
    leaderboard = []
    for name, result in model["evaluation"].items():
        test = result["test"]
        leaderboard.append(
            {
                "Model": name,
                "ROC-AUC": test["roc_auc"],
                "PR-AUC (AP)": test["pr_auc_average_precision"],
                "Brier score": test["brier"],
                "Log loss": test["log_loss"],
                "Precision": test["precision"],
                "Recall": test["recall"],
                "F1": test["f1"],
            }
        )
    st.dataframe(leaderboard, hide_index=True)
    st.caption("Threshold metrics use the predeclared evaluation threshold of 25%.")
    st.write(
        "These metrics reflect a historical test cohort. Performance can change across time and populations."
    )
