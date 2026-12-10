# Local Development & Reproducible Setup Guide

## 1. Prerequisites (Windows PowerShell)
- Python 3.14+
- Node.js 22+ & npm
- PostgreSQL 16+ running natively on Windows (or via Docker Compose in Section 6)

## 2. Database Setup (Native Windows PostgreSQL)

Create the application user and database via `psql`:

```powershell
& "C:\Program Files\PostgreSQL\19\bin\psql.exe" -U postgres -h localhost -p 5432
```
```sql
CREATE USER finsight_user WITH PASSWORD 'your_strong_password';
CREATE DATABASE finsight_db OWNER finsight_user;
\c finsight_db
GRANT ALL PRIVILEGES ON SCHEMA public TO finsight_user;
\q
```

Copy `.env.example` to `.env` and fill in your `POSTGRES_PASSWORD` and `DATABASE_URL`:

```powershell
Copy-Item .env.example .env
```

## 3. Python Environment & Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 4. Data Preparation, ETL & ML Training Order

1. Place raw datasets under `data/raw/` (`uci_credit_default/`, `olist_ecommerce/`, `lending_club/`, `synthetic_sme/`).
2. Run ETL pipelines into PostgreSQL & `data/processed/`:
   ```powershell
   .\.venv\Scripts\python.exe -m data_pipeline.run_pipeline --dataset uci
   .\.venv\Scripts\python.exe -m data_pipeline.run_pipeline --dataset olist
   .\.venv\Scripts\python.exe -m data_pipeline.run_pipeline --dataset synthetic_sme
   .\.venv\Scripts\python.exe -m data_pipeline.run_pipeline --dataset lending_club
   ```
3. Generate Phase 3 feature Parquet files:
   ```powershell
   .\.venv\Scripts\python.exe scripts/run_phase3_features.py
   ```
4. Train and register Phase 4 ML models:
   ```powershell
   .\.venv\Scripts\python.exe -m ml.credit_risk.train
   .\.venv\Scripts\python.exe -m ml.cashflow.train
   .\.venv\Scripts\python.exe -m ml.transaction_classification.train
   .\.venv\Scripts\python.exe -m ml.anomaly_detection.train
   ```

## 5. Running the Application & Tests

Backend (Terminal 1):
```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Frontend (Terminal 2):
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

Automated Tests:
```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -v
```

## 6. Optional Docker Compose Setup

If Docker Desktop is installed, copy `.env.example` to `.env` and run:
```powershell
docker compose up --build
```
- Frontend: `http://localhost:5173`
- Backend API: `http://localhost:8000/docs`
- PostgreSQL: `localhost:5432`
