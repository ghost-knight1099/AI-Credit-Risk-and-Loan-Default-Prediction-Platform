# Architecture and audit data

```mermaid
flowchart LR
    U[UCI archive] --> V[Checksum and schema validation]
    V --> T[Stratified split, preprocessing, fitting and calibration]
    T --> R[Held-out reports]
    T --> M[Trusted local versioned model]
    M --> A[FastAPI]
    S[Streamlit] -->|HTTP| A
    A -->|Transactional audit insert| P[PostgreSQL]
```

The API loads the selected model once per worker at startup. Metadata pins the feature order,
artifact format and scikit-learn version. Training excludes the ID and demographics.
The dashboard fetches status and evaluation metadata over HTTP. Its form submits only account-history
fields. Invalid request responses contain field locations and error types, and omit raw field values.
Successful scoring associates a generated request ID with log entries and a separate prediction UUID
with the audit row. Audit transactions must commit before either scoring endpoint returns success.

Audit rows store the prediction UUID, timestamp, model version, calibrated PD, band, horizon,
scoring latency and explanation status. PostgreSQL stores timezone-aware timestamps. Use UTC when
displaying or exporting records. Audit rows contain no applicant contact details, demographic fields,
request body or feature contributions. Local operators own retention. For an illustrative 30-day policy,
run the following with an authorized database maintenance role and apply the same policy to backups.

```sql
DELETE FROM prediction_audit
WHERE created_at < CURRENT_TIMESTAMP - INTERVAL '30 days';
```

By default, the app serves on a local port and sends no cross-origin access headers. Before exposing a
shared service, add authentication, TLS, rate limits, a deployment-specific retention policy and
access controls for model artifacts, audit data and logs. Treat the educational model as historical
until independent validation demonstrates suitability for any proposed use.
