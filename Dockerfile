FROM python:3.11-slim-bookworm

LABEL org.opencontainers.image.source="https://github.com/saadid10/Football_Tactical_AI"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    FOOTBALL_AI_ENV=production \
    FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS=0 \
    FOOTBALL_AI_ALLOW_PUBLIC_REGISTRATION=0 \
    FOOTBALL_AI_SQLITE_WAL=1 \
    FOOTBALL_AI_DB_PATH=/var/lib/football-ai/football_ai.db \
    FOOTBALL_AI_CHAMPION_PACKAGE=/opt/app/champion \
    FOOTBALL_AI_WORKERS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        fonts-dejavu-core libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/app
COPY requirements-mlops-lock.txt requirements-prod.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-prod.txt \
    && python -m pip check

COPY api/ ./api/
COPY src/ ./src/
COPY scripts/__init__.py scripts/bootstrap_admin.py scripts/ci_verify_package.py ./scripts/
COPY models/ ./models/
COPY reports/ ./reports/
COPY ci-package/ ./champion/

ARG MODEL_SHA
ENV FOOTBALL_AI_CHAMPION_SHA256=${MODEL_SHA}

RUN groupadd --system --gid 10001 football \
    && useradd --system --uid 10001 --gid football --home /opt/app football \
    && mkdir -p /var/lib/football-ai /tmp/matplotlib \
    && chown -R football:football /var/lib/football-ai /tmp/matplotlib
USER football

# The exact joblib from MLflow must pass the same integrity contract as the API.
RUN python -m scripts.ci_verify_package --package /opt/app/champion --expected-sha "${MODEL_SHA}"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()" || exit 1
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers \"${FOOTBALL_AI_WORKERS:-1}\""]
