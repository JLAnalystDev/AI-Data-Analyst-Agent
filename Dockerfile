# Phase 23 production-oriented image for the AI Data Analyst Agent.
#
# STATUS: this Dockerfile was authored and statically validated in an
# environment without a Docker daemon. `docker build` was NOT executed. See
# phase23/PHASE23_REPORT.md.
#
# Build:  docker build -t ai-data-analyst:phase23 .
# Run:    docker run --rm -p 8501:8501 \
#           -e AUTH_ENABLED=true -e AUTH_ADMIN_PASSWORD='<strong-password>' \
#           -v analyst-data:/app/data -v analyst-reports:/app/reports/output \
#           ai-data-analyst:phase23
#
# SECURITY: the app runs as a non-root user and reads every setting from the
# environment. No secret is baked into the image. Note that with the default
# AUTH_ENABLED=false every session is an admin, so the container must not be
# published on a routable address unless multi-user mode is enabled.

# CPython 3.14 is the only interpreter version verified by Phase 23
# (baseline: 344 passed on 3.14.5). 3.14-slim keeps the image small; the
# numeric and plotting stack is installed from binary wheels, so no compiler
# toolchain is required.
FROM python:3.14-slim-bookworm

# Deterministic, non-root runtime identity. The numeric stack does not need a
# Fortran toolchain because all dependencies resolve to wheels on this image.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=0 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    DATABASE_URL=sqlite:///data/analysis_history.db \
    DATASET_STORAGE_DIR=data/raw

WORKDIR /app

# Dependencies are installed from the verified pin set so the image is
# reproducible. Swap to requirements.txt for an open-range install.
COPY requirements.txt requirements-verified.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements-verified.txt \
    && python -m pip check

# Application code only. tests/, benchmarks/, docs/, and CI configuration are
# excluded by .dockerignore and are not needed to serve the application.
COPY healthcheck.py app.py history.py ./
COPY agent/ ./agent/
COPY analyzer/ ./analyzer/
COPY auth/ ./auth/
COPY domain/ ./domain/
COPY logs/ ./logs/
COPY persistence/ ./persistence/
COPY reports/ ./reports/
COPY services/ ./services/
COPY ui/ ./ui/

# Writable runtime paths: SQLite database, raw dataset objects, generated
# report artifacts, rotating logs. Each is a documented volume candidate.
RUN useradd --create-home --uid 10001 analyst \
    && mkdir -p /app/data/raw /app/reports/output /app/logs \
    && chown -R analyst:analyst /app

USER analyst

EXPOSE 8501

# Liveness only: Streamlit serves /_stcore/health, and healthcheck.py --live
# performs the request with CPython alone so no curl/wget is required.
# The deeper readiness preflight is `python healthcheck.py`.
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD ["python", "healthcheck.py", "--live", "--quiet"]

# Exec form so Streamlit receives SIGTERM directly and shuts down cleanly.
# `python -m streamlit` is used instead of the console-script shim so the
# container, CI, and local verification all use the identical invocation.
CMD ["python", "-m", "streamlit", "run", "app.py"]
