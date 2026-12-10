# FinSight AI — API Reference (`/api/v1`)

Base URL (local development): `http://127.0.0.1:8000/api/v1`  
Interactive Swagger UI: `http://127.0.0.1:8000/docs`

---

## 1. System & Workspace

| Method | Path | Purpose | Status Codes |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | API liveness check (`app_name`, `environment`, `api_version`) | `200` |
| `GET` | `/health/db` | PostgreSQL connectivity check (`SELECT 1`) | `200`, `503` |
| `GET` | `/workspace/modes` | List v1 single-workspace view modes (`sme_owner`, `credit_analyst`) | `200` |

---

## 2. Businesses & Data Ingestion

| Method | Path | Purpose | Request / Query | Status Codes |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/businesses` | List all SME profiles with latest unified balance & EMI | — | `200` |
| `POST` | `/businesses` | Create a new SME profile | JSON (`business_id`, `business_name`, `industry`, `business_location`, `business_start_date`, `initial_cash_balance >= 0`) | `201`, `409`, `422` |
| `GET` | `/businesses/{business_id}` | Get business profile + financial health summary | Path `business_id` | `200`, `404` |
| `POST` | `/data/upload` | Validate, quarantine, deduplicate & ingest transactions CSV | `multipart/form-data` (`file`, optional `business_id`) | `200`, `400` |
| `GET` | `/data/sample-template` | Download sample SME transactions CSV template | — | `200`, `404` |

---

## 3. Financial Health

| Method | Path | Purpose | Query Params | Status Codes |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/financial-health/{business_id}` | Unified cash balance, operating balance, revenue, expenses, repayments, receivables, EMI, loans, and daily series | Optional `start_date`, `end_date` (`YYYY-MM-DD`) | `200`, `404` |

---

## 4. Credit Risk Assessment (Decision Support Only)

| Method | Path | Purpose | Request / Query | Status Codes |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/credit-risk/predict` | Estimate calibrated PD, risk band, and top-5 SHAP drivers; persists audit row | JSON (`dataset_schema`: `"lending_club"` \| `"uci_credit_default"`, optional `business_id`, `analyst_notes`, `features`) | `200`, `404`, `422`, `503` |
| `GET` | `/credit-risk/history` | List prediction audit trail | Query `limit` (`1..200`, default `50`) | `200` |
| `GET` | `/credit-risk/evaluation` | Return benchmark model metrics report | — | `200`, `404` |

---

## 5. Cash Flow Forecasting & Scenario Simulator

| Method | Path | Purpose | Request Body | Status Codes |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/cashflow/forecast` | Generate 7, 30, or 90-day daily cash flow & balance forecast with 80% bounds | `{"business_id": "SME001", "horizon_days": 30}` (`7 \| 30 \| 90`) | `200`, `400`, `404`, `422`, `503` |
| `POST` | `/cashflow/scenario` | Simulate delayed customer payments and/or expense changes over baseline forecast | `{"business_id": "SME001", "horizon_days": 30, "delayed_customer_pct": 20.0, "delay_days": 15, "expense_increase_pct": 0.0}` | `200`, `400`, `404`, `422`, `503` |

---

## 6. Transactions & Anomaly Intelligence

| Method | Path | Purpose | Request / Query | Status Codes |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/transactions/{business_id}` | Paginated, filterable ledger | Query `category`, `transaction_type`, `search`, `limit`, `offset` | `200`, `404` |
| `POST` | `/transactions/categorize` | Predict categories for descriptions (TF-IDF + Logistic Regression) | `{"descriptions": ["Office and premises rent"]}` | `200`, `422`, `503` |
| `PATCH` | `/transactions/{transaction_id}/category` | Save human-verified category feedback | `{"category": "Rent"}` | `200`, `404` |
| `POST` | `/anomalies/{business_id}/scan` | Run Isolation Forest outlier scan & persist alerts | — | `200`, `404`, `503` |
| `GET` | `/anomalies/{business_id}` | Retrieve flagged transactions & plain-English explanations | — | `200`, `404` |
| `PATCH` | `/anomalies/{anomaly_id}/review` | Mark alert `pending_review`, `legitimate`, or `suspicious` | `{"review_status": "legitimate"}` | `200`, `404`, `422` |

---

## 7. Early Financial Warnings & Data Pipeline Ops

| Method | Path | Purpose | Request / Query | Status Codes |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/warnings/{business_id}/evaluate` | Evaluate transparent rule-based financial stress signals | — | `200`, `404` |
| `GET` | `/warnings/{business_id}` | Retrieve stored early warnings | — | `200`, `404` |
| `PATCH` | `/warnings/{warning_id}/acknowledge` | Mark warning reviewed or reopen | `{"is_acknowledged": true}` | `200`, `404` |
| `GET` | `/pipeline-runs` | List ETL execution history (`limit`: `1..200`) | Query `limit` | `200` |
| `GET` | `/data-quality/batch/{batch_id}` | Inspect quality checks and quarantined sample rows for a batch | — | `200`, `404` |
| `GET` | `/data-quality/{source_dataset}` | Inspect latest quality report for a dataset | — | `200`, `404` |
| `GET` | `/models` | List registered ML models and active status | — | `200` |
| `GET` | `/olist/sellers` | Top Olist marketplace sellers by GMV (`limit`: `1..100`) | Query `limit` | `200` |
