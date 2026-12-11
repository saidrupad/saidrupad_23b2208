# syntax=docker/dockerfile:1
# Multi-stage build: (1) web UI, (2) model download + int4 conversion, (3) slim CPU runtime.
# Models are baked into the image (~1.4 GB) so the container starts fully offline.

# ---- 1. frontend ------------------------------------------------------------------------------
FROM node:24-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. models ---------------------------------------------------------------------------------
FROM python:3.12-slim AS models
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-build.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-build.txt
COPY scripts/download_models.py scripts/
RUN python scripts/download_models.py \
 && rm -rf models/hf/Qwen2.5-0.5B-Instruct models/ort/cache models/vits-piper-en_US-ryan-medium models/vits-piper-en_GB-alba-medium

# ---- 3. runtime -----------------------------------------------------------------------------------
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ backend/
COPY --from=models /app/models models/
COPY --from=web /web/dist frontend/dist/
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s --retries=3 \
  CMD curl -fs http://127.0.0.1:8000/api/health | grep -q '"status":"ready"' || exit 1
CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
