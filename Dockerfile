# Stage 1: Build React JSX frontend
FROM node:22-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Production FastAPI + ML serving container
FROM python:3.14-slim
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend \
    APP_ENV=production \
    SERVE_FRONTEND=true

COPY requirements-prod.txt /app/requirements-prod.txt
RUN pip install --no-cache-dir -r /app/requirements-prod.txt

COPY backend /app/backend
COPY data_pipeline /app/data_pipeline
COPY ml /app/ml
COPY scripts /app/scripts
COPY data/sample /app/data/sample
COPY data/demo /app/data/demo
COPY --from=frontend-build /app/frontend/dist /app/frontend/dist

EXPOSE 8000

CMD ["sh", "-c", "python scripts/bootstrap_deploy.py && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
