# syntax=docker/dockerfile:1.7
FROM python:3.11-slim-bookworm AS base

ARG TORCH_INDEX_URL=""
ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/models/sentence-transformers

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      curl \
      libgl1 \
      libglib2.0-0 \
      libgomp1 \
      poppler-utils \
      postgresql-client \
      tesseract-ocr \
      tesseract-ocr-eng \
      tesseract-ocr-spa \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid "${APP_GID}" app && useradd --uid "${APP_UID}" --gid app --create-home app
WORKDIR /app

COPY pyproject.toml README.md LICENSE NOTICE.md ./
COPY src ./src
RUN if [ -n "${TORCH_INDEX_URL}" ]; then \
      python -m pip install --index-url "${TORCH_INDEX_URL}" torch; \
    fi \
    && python -m pip install ".[all]"

COPY configs ./configs
COPY scripts ./scripts
RUN mkdir -p /app/data /models /home/app/.cache \
    && chown -R app:app /app /models /home/app/.cache

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=8s --start-period=45s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health/live || exit 1

FROM base AS production
CMD ["uvicorn", "boe_rag.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

FROM base AS test
USER root
RUN python -m pip install ".[dev]"
COPY tests ./tests
RUN chown -R app:app /app/tests
USER app
CMD ["python", "-m", "pytest"]
