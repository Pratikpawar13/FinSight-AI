FROM python:3.14-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY backend /app/backend
COPY data_pipeline /app/data_pipeline
COPY ml /app/ml
COPY data/sample /app/data/sample

EXPOSE 8000

CMD ["sh", "-c", "python -m app.infrastructure.database.init_db && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
