# Free Cloud Deployment Guide (Render + Neon / Aiven PostgreSQL)

FinSight AI is configured for **single-service free cloud deployment**:
- One Docker container builds the React frontend (`frontend/dist`) and serves both the UI (`/`), API (`/api/v1/...`), and Swagger docs (`/docs`) from FastAPI.
- `scripts/bootstrap_deploy.py` automatically creates the 18 PostgreSQL tables, seeds the 75 Synthetic SME demo profiles (if the database is empty), and registers the 5 pre-trained `.joblib` models on first boot.

---

## Step 1: Create a Free PostgreSQL Database (No 30-Day Expiry)

1. Create a free account at **Neon** (`https://neon.tech`) or **Aiven** (`https://aiven.io` — free PostgreSQL tier).
2. Create a new PostgreSQL database (e.g., `finsight_db`).
3. Copy the connection string (`DATABASE_URL`), which looks like:
   ```text
   postgresql://user:password@your-host.neon.tech/finsight_db?sslmode=require
   ```
   *(FinSight AI automatically converts `postgres://` and `postgresql://` to `postgresql+psycopg://` on startup.)*

---

## Step 2: Deploy Free Web Service on Render

1. Sign in to **Render** (`https://render.com`) using your GitHub account.
2. Click **New +** → **Blueprint** (or **Web Service**) and connect **`Pratikpawar13/FinSight-AI`** (`main` branch).
   - If using **Blueprint**: Render reads `render.yaml` automatically.
   - If using **Web Service** manually:
     - **Runtime:** `Docker`
     - **Dockerfile Path:** `./Dockerfile`
     - **Instance Type:** `Free`
     - **Health Check Path:** `/api/v1/health`
3. Under **Environment Variables**, add:
   - `DATABASE_URL` = your Neon/Aiven PostgreSQL connection string from Step 1
   - `APP_ENV` = `production`
   - `SERVE_FRONTEND` = `true`
4. Click **Deploy**.
   - First boot builds the Docker image (~3–5 minutes), seeds the 75 demo SMEs into PostgreSQL (~15 seconds), and opens your public URL `https://finsight-ai-xxxx.onrender.com`.

---

## Notes on Free-Tier Behavior
- Render's free web service spins down after 15 minutes of inactivity; the first request after sleep takes ~30–50 seconds to wake up.
- Local development (`uvicorn` on port `8000` + `npm run dev` on port `5173` + local Windows PostgreSQL) remains completely unchanged.
