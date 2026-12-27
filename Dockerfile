FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    REQUEST_LOG=/data/logs/requests.jsonl \
    MODEL_DIR=/models/merged \
    RATE_LIMIT_PER_MIN=60 \
    MAX_INPUT_CHARS=20000

WORKDIR /app

# Install uv for deterministic lockfile installs.
COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --group ml

COPY label ./label
COPY train ./train
COPY serve ./serve
COPY monitor ./monitor
COPY eval ./eval
COPY data/gold ./data/gold

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /data/logs /models/merged \
    && chown -R appuser:appuser /app /data /models

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD /app/.venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["/app/.venv/bin/uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
