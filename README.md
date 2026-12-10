# FinSight AI — SME Credit Risk & Cash Flow Intelligence Platform

FinSight AI is an end-to-end financial data engineering, machine learning, and decision-support application designed to answer:

> *"Can historical financial transactions and repayment behaviour help identify potential SME liquidity problems and financial risks before they occur?"*

---

## Architecture Overview

Built with **Clean Architecture** (`Presentation -> Application -> Domain <- Infrastructure`) and separate offline ETL (`data_pipeline/`) and ML (`ml/`) modules:

```mermaid
flowchart LR
    RAW["Raw Datasets<br/>(UCI, Olist, LendingClub, Synthetic SME)"] --> ETL["Python ETL Pipeline<br/>(Validate, Quarantine, Deduplicate)"]
    ETL --> PG[("PostgreSQL<br/>(18 Operational & Audit Tables)")]
    ETL --> PROC["Processed Parquet<br/>(data/processed/)"]
    PROC --> ML["ML Training & Calibration<br/>(XGBoost, LightGBM, ARIMA, TF-IDF, Isolation Forest, SHAP)"]
    ML --> ART["Saved .joblib Bundles"]
    PG --> API["FastAPI Backend (/api/v1)<br/>(Clean Architecture)"]
    ART --> API
    API --> UI["React JSX + Recharts UI<br/>(8 Financial Intelligence Screens)"]
```

---

## Key Features

1. **Financial Health Dashboard:** Unified cash balance (combining operating ledger and loan repayments without double-counting), revenue/expense trends, overdue receivables, upcoming EMIs, and date-range filtering.
2. **Credit Risk Assessment (Decision Support Only):** Separate calibrated models for **UCI Credit Default** and **LendingClub (2014–2018)** with `Low / Moderate / High / Critical` risk bands, top-5 **SHAP** drivers, model benchmark comparison, and persistent audit trail.
3. **Cash Flow Forecasting & Scenario Simulator:** 7, 30, and 90-day daily cash balance forecasts with 80% uncertainty intervals plus an interactive delayed-payment / expense-spike simulator.
4. **Transaction Intelligence:** Paginated, searchable ledger, TF-IDF transaction categorization with human-in-the-loop category verification, and Isolation Forest outlier detection (`Pending Review / Legitimate / Suspicious`, never auto-labeled as fraud).
5. **Early Financial Warning System:** Transparent rule-based alerts triggered by negative/low projected cash buffers, EMI pressure, declining revenue, rising expenses, payment delays, and anomaly spikes.
6. **Data Engineering Operations:** Batch execution history, per-batch quality reports, quarantined invalid records (`quarantined_records`), registered model versions, and Olist multi-table seller summaries.

---

## Dataset Strategy & Honest Limitations

Each dataset serves a distinct role and is **never blindly merged**:

| Dataset | Purpose | Observed Scale | Limitations |
| :--- | :--- | :--- | :--- |
| **UCI Credit Default** | Credit risk algorithm benchmark | 30,000 rows (`22.12%` default) | Taiwanese consumer credit card data, not Indian SME loans. |
| **LendingClub** | Large-scale origination default modeling | 2.26M raw → 1,117,393 resolved 2014–2018 rows (200k stratified sample in DB) | US consumer loans with approval selection bias and 2018 right-censoring bias. |
| **Olist E-Commerce** | Multi-table ETL, dedup & warehouse joins | 9 CSVs (1.55M raw → 261,831 geo dups removed → 3,095 sellers) | Marketplace GMV is not a full SME bank statement. |
| **Synthetic SME** | Cash flow, dashboards, anomalies & warnings | 75 SMEs, 26,772 txns, 12,202 invoices, 75 loans, 2,263 repayments | Synthetic demo data; expense memos use fixed templates (`1.0` TF-IDF F1 reflects template uniformity). |

---

## Verified ML Evaluation Summary

- **UCI Credit Default (4,500 holdout rows):** Calibrated XGBoost ROC-AUC `0.7811`, PR-AUC `0.5454`, Brier `0.1343` (vs. uncalibrated Logistic Regression ROC-AUC `0.7553`, Brier `0.1926`).
- **LendingClub 2014–2018 (10,080 out-of-time 2018 rows, origination-only features):** Calibrated XGBoost ROC-AUC `0.7104`, PR-AUC `0.2949`, Brier `0.1273` (vs. Logistic Regression ROC-AUC `0.7003`, Brier `0.2094`).
- **Weekly Cash Flow (1,950 test weeks `>= 2026-07-01`):** `ARIMA(1,0,1)` MAE `₹155,469.09` (`84.72%` 80%-CI coverage), `XGBoost` `₹156,860.40`, `LightGBM` `₹157,007.09` (`77.03%` coverage) vs. `4-week MA` `₹182,713.67` and `Naive` `₹238,594.97`.

---

## Quick Start (Windows PowerShell)

See [docs/local_setup.md](docs/local_setup.md) for full PostgreSQL, ETL, ML training, and Docker instructions.

```powershell
# 1. Start Backend
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# 2. Start Frontend
cd frontend
npm run dev

# 3. Run Automated Tests
cd backend
..\.venv\Scripts\python.exe -m pytest -v
```

---

## Documentation Index

- [Local Setup Guide](docs/local_setup.md)
- [Free Cloud Deployment Guide (Render + Neon/Aiven)](docs/deployment.md)
- [Data Pipeline & Unified Cash Flow Methodology](docs/data_pipeline.md)
- [EDA & Feature Engineering Leakage Audit](docs/eda_and_features.md)
- [ML Evaluation & Limitations](docs/ml_evaluation.md)
- [API Reference (`/api/v1`)](docs/api_reference.md)
- [PostgreSQL Database Schema](docs/database_schema.md)
