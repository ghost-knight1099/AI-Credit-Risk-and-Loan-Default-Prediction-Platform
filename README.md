# Credit Risk and Loan Default Prediction

How much does a random forest improve on logistic regression when predicting next month's
credit card defaults? On 6,000 held-out accounts from Taiwan, the forest caught 58.85% of
defaults at a 25% risk threshold, up from 54.41%. Precision fell from 52.21% to 51.45%.

Run the [training pipeline](#reproduce-the-model) to reproduce the comparison, then open
the Streamlit dashboard to inspect a prediction for the [sample account](examples/applicant.json).
The data comes from 2005. Use fictional inputs only and keep this demo out of lending decisions.

## Dashboard

### Taiwan credit cards

Select **Load sample applicant**, then **Estimate default probability**. For this fictional
account, the model estimates a 19.92% chance of default next month. The table on the right
shows which inputs moved the raw score up or down before calibration.

![Sample assessment showing a 19.92% default estimate, medium risk band and feature contributions](docs/images/assessment.png)

### West Bengal microfinance

For a ₹4,000 loan, the [estimated probability](dashboard/west_bengal.json) of an unpaid balance
eight weeks after the due date rises from 2.21% on the regular schedule to 6.95% with a
two-month grace period. This comparison describes the historical cohort. It cannot establish
what changing the schedule would do for an individual borrower.

![Regular and grace-period schedules for a ₹4,000 loan differ by 4.74 percentage points](docs/images/microfinance.png)

The dashboard marks unsupported schedule comparisons as unavailable. The other Indian product
views calculate vehicle financing ratios, card utilisation or loan instalments only.

## Architecture

```mermaid
flowchart LR
    UCI[UCI ZIP] --> Train[pandas and scikit-learn]
    Train --> Model[Calibrated model]
    Model --> API[FastAPI]
    UI[Streamlit] <-->|Taiwan scoring| API
    API --> Audit[(PostgreSQL, SQLite or memory)]
    Study[West Bengal study] --> LR[Logistic regression]
    LR --> JSON[Scenario JSON] --> UI
```

| Directory | Contents |
| --- | --- |
| `src/credit_risk/` | Ingestion, features, training, inference, API and SQLAlchemy audit storage |
| `configs/`, `migrations/` | Training settings and Alembic database migrations |
| `dashboard/`, `examples/` | Streamlit interface, saved scenarios and hypothetical API input |
| `scripts/`, `tests/` | Scenario export, smoke checks and automated tests |
| `docs/`, `notebooks/`, `reports/` | Design notes, exploratory analysis and aggregate results |
| `data/`, `artifacts/` | Local datasets and fitted models excluded from Git |

## Taiwan card evaluation

Open **Held-out performance** to compare both models on the same 6,000 accounts.

![Held-out performance tab comparing logistic regression and random forest metrics](docs/images/performance.png)

| Held-out metric | Logistic baseline | Selected random forest |
| --- | ---: | ---: |
| ROC-AUC | 0.7719 | 0.7786 |
| PR-AUC (average precision) | 0.5527 | 0.5632 |
| Brier score | 0.1356 | 0.1339 |
| Log loss | 0.4354 | 0.4285 |
| Precision at 25% | 0.5221 | 0.5145 |
| Recall at 25% | 0.5441 | 0.5885 |
| F1 at 25% | 0.5328 | 0.5490 |

Both models use sigmoid calibration. The held-out set has 6,000 examples and 22.12% defaults.
See [evaluation JSON](reports/evaluation.json), the [calibration plot](reports/calibration.png) and
the [model card](docs/model_card.md).

## Reproduce the model

Use Python 3.12 from the project root. The commands create a virtual environment and install the
pinned dependency set. Ingestion verifies the official ZIP checksum and writes the EDA report. Training
writes the fitted model under `artifacts/local` and the two evaluation reports under `reports`.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv

$p = '.\.venv\Scripts\python.exe'
& $p -m pip install -r requirements.txt
& $p -m pip install --no-deps -e .
& $p -m credit_risk.data.ingest
& $p -m credit_risk.modeling.train --config configs/training.yaml
& $p -m pytest -q
& $p -m ruff check .
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m credit_risk.data.ingest
python -m credit_risk.modeling.train --config configs/training.yaml
python -m pytest -q
python -m ruff check .
```

If a shell cannot resolve the UCI host, acquire the ZIP using the link in [the dataset notes](docs/dataset.md),
place it at `data/raw/uci-350.zip` and rerun ingestion. SHA-256 verification still runs.

## Run with PostgreSQL and Docker Compose

Train on the host first. Copy `.env.example` to `.env` and set `POSTGRES_PASSWORD` and
`COMPOSE_DATABASE_URL` using the same database credentials. The URL format is
`postgresql+psycopg://credit_risk:<URL-encoded-password>@db:5432/credit_risk`. Use a strong local password.
Compose waits for PostgreSQL, runs Alembic and starts the API and dashboard. Services exposed to
the host bind to loopback.

```text
docker compose up --build
```

Open [the dashboard](http://127.0.0.1:8501), choose **Taiwan credit cards**, then **Load sample applicant**, and select
**Estimate default probability**. The [API documentation](http://127.0.0.1:8000/docs) includes the validation schema.
Use `docker compose down` to stop the project and retain the local PostgreSQL volume.

## Run without Docker

Set `AUDIT_BACKEND=postgres` and `DATABASE_URL` for an existing local PostgreSQL database, or use the
explicit **SQLite** backend below for a standalone demo with persistent audit rows. SQLite and PostgreSQL
both require the migration. Set the environment variables in the API terminal. For a volatile demo set
`AUDIT_BACKEND=memory` and skip migrations. That mode keeps the latest 1,000 audit entries until restart.

**Windows PowerShell, API terminal**

```powershell
$p = '.\.venv\Scripts\python.exe'
$env:AUDIT_BACKEND = 'sqlite'
$env:DATABASE_URL = 'sqlite:///credit_risk.sqlite3'
& $p -m alembic upgrade head
& $p -m uvicorn credit_risk.api.main:app --host 127.0.0.1 --no-access-log
```

**Linux or macOS, API terminal**

```bash
source .venv/bin/activate
export AUDIT_BACKEND=sqlite
export DATABASE_URL=sqlite:///credit_risk.sqlite3
python -m alembic upgrade head
python -m uvicorn credit_risk.api.main:app --host 127.0.0.1 --no-access-log
```

**Windows dashboard terminal**

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

**Linux or macOS dashboard terminal**

```bash
source .venv/bin/activate
python -m streamlit run dashboard/app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

## Try the API

`GET /health` returns `{"status":"ok"}`. For scoring, send the complete
[sample applicant](examples/applicant.json) with a NT$100,000 credit limit. The response includes
`probability_of_default`, `risk_band`, `model_version` and `explanation_status`.

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/v1/explain -Method Post -ContentType application/json -InFile examples/applicant.json
```

```bash
curl --fail-with-body -H 'Content-Type: application/json' --data-binary @examples/applicant.json http://127.0.0.1:8000/api/v1/explain
```

`GET /health` reports liveness. `GET /ready` checks the model and audit table. `GET /api/v1/model`
returns model metadata, the applicant schema and held-out metrics. `POST /api/v1/predict` skips explanations.
`POST /api/v1/explain` includes signed feature contributions when available. Both scoring endpoints audit
before reporting success. Invalid requests return 422, bodies over 16 KiB return 413 and unavailable model or
audit storage returns 503. Band defaults are LOW below 10%, MEDIUM from 10% to under 25%, and HIGH from
25% upward. Override them with `LOW_RISK_THRESHOLD` and `HIGH_RISK_THRESHOLD` in the API environment.

Run `python scripts/smoke.py` while both services are up. For the PostgreSQL integration test, set
`TEST_POSTGRES_URL` to a **disposable** database, since the test applies and rolls back the audit migration.
Rebuild the model with the locked environment if readiness reports an incompatible artifact. For audit
readiness failures, check `AUDIT_BACKEND`, the URL driver, database connectivity and `alembic current`.
Use only local model artifacts you trained or explicitly trust. Joblib deserialization runs code.

## Data and limitations

The [Taiwan dataset](docs/dataset.md) describes a 2005 cohort. Its test scores do not demonstrate
performance on current borrowers or other markets. Explanations describe model behaviour.

The dashboard includes scenarios derived from [Field, Pande, Papp and Rigol (2013)](https://doi.org/10.3886/E112672V1),
© American Economic Association. Both datasets are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
To regenerate the scenarios, extract the study archive so that
`112672-V1/Publication-Data-and-Do-Files/Grace-Period-Data.dta` exists, then run
`python scripts/train_west_bengal.py` in the activated environment. This replaces the scenario JSON.
The source archive and its separately licensed scripts are excluded.

Future work could evaluate calibration on newer cohorts and validate additional products against
licensed repayment outcomes.

## Further reading

- [Data source and schema](docs/dataset.md)
- [Architecture, privacy and retention](docs/architecture.md)
- [Optional AWS guide](docs/aws_deployment.md)

## Licence

The code is available under the [MIT licence](LICENSE). The datasets retain their own
licences and attribution requirements described above.
