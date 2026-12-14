# AegisFlow - Multi-Worker Autonomous AI & Risk Orchestration Engine
# One-command production image:  docker compose up --build
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first so the layer is cached until requirements.txt changes.
COPY requirements.txt ./
RUN pip install -r requirements.txt

# Non-root runtime user (uid/gid 1000) owning the app and the data directory.
RUN groupadd --system --gid 1000 aegis \
    && useradd --system --uid 1000 --gid aegis --home-dir /app --shell /usr/sbin/nologin aegis \
    && mkdir -p /app/aegisflow_data \
    && chown -R aegis:aegis /app

# Application code (includes aegisflow/static/index.html, the Mission Control UI).
COPY --chown=aegis:aegis aegisflow/ ./aegisflow/
COPY --chown=aegis:aegis run.py ./

USER aegis

EXPOSE 8000

# python is always present in the slim image; curl is not.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["python", "run.py", "--host", "0.0.0.0", "--port", "8000"]
