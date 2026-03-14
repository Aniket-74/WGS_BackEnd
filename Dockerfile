# ==============================================================================
#  Dockerfile — Gene Mutation Classification API
# ==============================================================================
#  Multi-stage build: slim Python 3.11 image with only production deps.
#
#  Build:  docker build -t gene-classifier-api .
#  Run:    docker run -p 8000:8000 gene-classifier-api
# ==============================================================================

FROM python:3.11-slim AS base

# Prevent Python from writing .pyc and enable unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# ── Install system deps ──────────────────────────────────────────────────
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc && \
    rm -rf /var/lib/apt/lists/*

# ── Install Python deps (cached layer) ──────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Copy application code ───────────────────────────────────────────────
COPY . .

# ── Create directory for SQLite database ─────────────────────────────────
RUN mkdir -p /app/app/db

# ── Expose port ──────────────────────────────────────────────────────────
EXPOSE 8000

# ── Health check ─────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1

# ── Run server ───────────────────────────────────────────────────────────
CMD ["python", "-m", "app.main"]
