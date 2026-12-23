# Data source and exploration

I-Cheng Yeh, Default of Credit Card Clients (2009), UCI Machine Learning Repository.
[Dataset and license](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
 · [DOI](https://doi.org/10.24432/C55S3H). CC BY 4.0.

The model estimates October 2005 credit card default in a historical Taiwanese cohort from April–September
2005 records. The pinned dataset release is UCI dataset 350, identified by the ZIP SHA-256 in the
[generated EDA report](../reports/dataset.json). Run `python -m credit_risk.data.ingest` to reproduce.
The report summarizes missingness, repeated rows, observed ranges, status codes and target balance.

The canonical mapping lives in `credit_risk.data.validate.SOURCE_MAPPING`. Suffix 1 is September and 6
is April. Amounts are in New Taiwan dollars. Bill balances may be negative. Repayment code −1 denotes
timely payment and positive values represent months overdue, with 9 covering nine or more months.
UCI's prose leaves −2 and 0 unspecified. The model preserves them as separate observed categories.

Source ID and the target never enter the model. Sex, age, education and marital status are reserved for
aggregate offline checks. The data lacks a recurring borrower identifier. Exact feature repeats can reflect
different accounts and are retained. This snapshot split measures within-cohort performance.
