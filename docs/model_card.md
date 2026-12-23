# Model card

This model estimates historical next-month credit card payment default for an educational demonstration.
Training uses UCI 350. The cohort is Taiwan in 2005. Performance is specific to the held-out subset of
that cohort. The model is unsuitable for underwriting, modern portfolio transfer or automatic decisions.

## Training and evaluation

Seed 42 produces a stratified 60/20/20 split. Both estimators use training-only standardization and
one-hot repayment categories. Logistic regression is the baseline. The forest uses a fixed small CPU
configuration. For each estimator, validation Brier score selects raw or sigmoid-adjusted probabilities.
The same score selects the family, so validation numbers are selection estimates. The sigmoid is itself
fit on validation, adding optimism to the calibrated validation score. Held-out metrics are calculated
after all selections. The decision-metric threshold of 0.25 is fixed to the illustrative HIGH band before
evaluation. It has no operating policy or cost-based justification.

[Held-out evaluation](../reports/evaluation.json) includes prevalence, discrimination, calibration and
threshold-based metrics. The [calibration plot](../reports/calibration.png) uses ten quantile bins.

## Subgroups and limitations

The report includes counts, recall, false positive rate, mean PD and observed prevalence by source sex,
education, marital code and decade of age. Small denominators suppress rates. The available rates are
descriptive estimates with sampling uncertainty, especially near the minimum support. Source categories
are limited and may include undocumented codes. Removing demographic features does not prevent proxy
effects. The project neither establishes fairness nor validates any credit policy.
