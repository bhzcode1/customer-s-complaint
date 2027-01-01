FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    REQUEST_LOG=/data/logs/requests.jsonl \
    MODEL_DIR=/models/merged \
    RATE_LIMIT_PER_MIN=60 \
    MAX_INPUT_CHARS=20000 \
    MAX_BODY_BYTES=262144 \
    QUEUE_TIMEOUT_SECONDS=30 \
    MAX_QUEUE=8 \
    EAGER_LOAD=1 \
    DOCS_ENABLED=0

WORKDIR /app

# Install uv for deterministic lockfile installs.
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

# Install the locked runtime dependencies with the CPU-only PyTorch wheels.
# The lockfile resolves torch from PyPI, which pulls multi-GB CUDA wheels on Linux;
# filtering the CUDA-only transitive packages and installing torch via
# --torch-backend cpu keeps the image ~3 GB smaller and works without a GPU.
COPY pyproject.toml uv.lock ./
RUN uv venv /app/.venv --python /usr/local/bin/python3.11 \
    && uv export --frozen --no-dev --group ml --no-hashes --no-emit-project \
        --output-file /tmp/requirements.txt \
    && grep -vE '^(nvidia-|cuda-|triton)' /tmp/requirements.txt > /tmp/requirements-cpu.txt \
    && uv pip install --python /app/.venv/bin/python --torch-backend cpu --no-cache \
        -r /tmp/requirements-cpu.txt \
    && rm /tmp/requirements.txt /tmp/requirements-cpu.txt

# Create the non-root user after installing dependencies: chowning the whole
# virtualenv would copy it into a second layer and double the image size.
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /data/logs /models/merged \
    && chown -R appuser:appuser /data /models

COPY --chown=appuser:appuser label ./label
COPY --chown=appuser:appuser train ./train
COPY --chown=appuser:appuser serve ./serve
COPY --chown=appuser:appuser monitor ./monitor
COPY --chown=appuser:appuser eval ./eval
COPY --chown=appuser:appuser web ./web
COPY --chown=appuser:appuser data/gold ./data/gold

USER appuser

EXPOSE 8000

# Readiness (not liveness): /ready is 503 until the model or demo extractor is available.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD /app/.venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3)"

CMD ["/app/.venv/bin/uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
