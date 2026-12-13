# Multi-stage build for Google Cloud Run (NVIDIA L4 GPU)
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install into a dedicated venv so non-root runtime user has full read/execute access
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


# Final runtime stage
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME="/app/.cache/huggingface" \
    PORT=8080

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

RUN mkdir -p /app/models /app/uploads /app/static /app/.cache/huggingface

COPY app.py .
COPY requirements.txt .
COPY models/labels.json ./models/labels.json
COPY static/ ./static/

# Bake fine-tuned weights and ViT config into the image for fast, reliable Cloud Run cold starts
ARG PREFETCH_MODEL=true
ARG GOOGLE_DRIVE_FILE_ID=1rZ94j8-kjbjWqGZ8JXAe_AWmdMNFPMfT
RUN if [ "$PREFETCH_MODEL" = "true" ]; then \
      python -c "import gdown; gdown.download('https://drive.google.com/uc?id=${GOOGLE_DRIVE_FILE_ID}', '/app/models/vit_model.pth', quiet=False)" && \
      python -c "from transformers import AutoConfig; AutoConfig.from_pretrained('google/vit-base-patch16-224')"; \
    fi

# Non-root user for Cloud Run security
RUN useradd -m -u 1000 verishield && \
    chown -R verishield:verishield /app

USER verishield

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\", \"8080\")}/health').read()" || exit 1

# Single Gunicorn worker with 8 threads keeps one GPU model copy in VRAM while handling concurrent requests
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 8 --timeout 0 --preload app:app"]
