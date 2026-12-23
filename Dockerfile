FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
ENV TRIAGE_DATA_PATH=/data/complaints_2026.csv.xz \
    TRIAGE_MODEL_PATH=/artifacts/triage_model.joblib \
    TRIAGE_METRICS_PATH=/artifacts/eval_metrics.json \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
