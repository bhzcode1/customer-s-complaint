"""Phase 8: production-hardened HTTP service for complaint extraction.

POST /extract {"narrative": "...", "complaint_id": optional, "received": optional ISO date}
  -> {"label": {...} | null, "valid": bool, "notes": [...], "latency_ms": int, "request_id": str}
GET  /health -> {"status": "ok", "model": "..."}          (liveness, always public)
GET  /ready  -> {"status": "ready" | "not_loaded", ...}   (readiness)

Production controls (all stdlib, no extra dependencies):
- Input validation: non-empty stripped narrative, configurable max length (MAX_INPUT_CHARS=20000).
- Optional API-key auth: set API_KEY env var to require X-API-Key (constant-time compare).
- Per-client sliding-window rate limiting (RATE_LIMIT_PER_MIN=60; 0 disables).
- Safe error handling: unhandled errors return clean JSON with request_id (no tracebacks).
- Schema guarantee: every returned non-null label is re-validated against label.schema.validate().
- Thread-safe append-only JSONL request log for drift monitoring (REQUEST_LOG).

Run:  MODEL_DIR=models/qwen7b_student_05b/merged uv run --group ml uvicorn serve.app:app --port 8000
"""

import hmac
import json
import os
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi import Request as FastAPIRequest
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "label"))
from schema import validate  # noqa: E402

LOG = Path(os.environ.get("REQUEST_LOG", ROOT / "data" / "logs" / "requests.jsonl"))
DEFAULT_MAX_INPUT_CHARS = int(os.environ.get("MAX_INPUT_CHARS", "20000"))
DEFAULT_RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT_PER_MIN", "60"))


class ExtractionRequest(BaseModel):
    narrative: str = Field(..., min_length=1, max_length=20_000)
    complaint_id: str | None = Field(default=None, max_length=128)
    received: str | None = Field(default=None, max_length=32)

    @field_validator("narrative")
    @classmethod
    def non_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("narrative must not be blank")
        return stripped


class RateLimiter:
    """Thread-safe in-memory sliding-window rate limiter (per client IP)."""

    def __init__(self, max_per_minute: int):
        self.max_per_minute = max_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        """Returns (allowed, retry_after_seconds)."""
        if self.max_per_minute <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_per_minute:
                retry_after = max(1, int(60.0 - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


def create_app(
    extractor=None,
    log_path=LOG,
    api_key: str | None = None,
    rate_limit_per_min: int | None = None,
    max_input_chars: int | None = None,
):
    """extractor: object with .extract(text) -> (label, notes, raw, seconds) and .name.
    Loaded from MODEL_DIR on first use when not given (tests pass a fake)."""
    app = FastAPI(title="complaint-extraction", version="1.0.0")
    state = {"extractor": extractor}
    gen_lock = threading.Lock()   # one generation at a time: model is not thread-safe
    log_lock = threading.Lock()   # prevent interleaved JSONL writes under concurrency
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    configured_key = os.environ.get("API_KEY") if api_key is None else api_key
    limit = DEFAULT_RATE_LIMIT_PER_MIN if rate_limit_per_min is None else rate_limit_per_min
    char_cap = DEFAULT_MAX_INPUT_CHARS if max_input_chars is None else max_input_chars
    limiter = RateLimiter(limit)

    def get_extractor():
        if state["extractor"] is None:
            sys.path.insert(0, str(ROOT / "train"))
            from predict import Student
            model_dir = os.environ.get("MODEL_DIR")
            if not model_dir:
                raise RuntimeError("MODEL_DIR environment variable is not set")
            state["extractor"] = Student(model_dir, int8=os.environ.get("INT8") == "1")
        return state["extractor"]

    def check_auth(x_api_key: str | None):
        if configured_key:
            if not x_api_key or not hmac.compare_digest(x_api_key, configured_key):
                raise HTTPException(status_code=401, detail="invalid or missing API key")

    def enforce_rate_limit(request: FastAPIRequest):
        client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = limiter.allow(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="rate limit exceeded",
                headers={"Retry-After": str(retry_after)},
            )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: FastAPIRequest, exc: Exception):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return JSONResponse(
            status_code=500,
            content={"error": "internal server error", "request_id": req_id},
            headers={"X-Request-ID": req_id},
        )

    @app.get("/health")
    def health():
        ex = state["extractor"]
        return {"status": "ok", "model": ex.name if ex else os.environ.get("MODEL_DIR", "not loaded")}

    @app.get("/ready")
    def ready():
        ex = state["extractor"]
        if ex is not None or os.environ.get("MODEL_DIR"):
            return {"status": "ready", "loaded": ex is not None}
        return JSONResponse(status_code=503, content={"status": "not_ready", "loaded": False})

    @app.post("/extract")
    def extract(
        req: ExtractionRequest,
        request: FastAPIRequest,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ):
        req_id = str(uuid.uuid4())
        request.state.request_id = req_id
        check_auth(x_api_key)
        enforce_rate_limit(request)

        if len(req.narrative) > char_cap:
            raise HTTPException(status_code=413, detail=f"narrative exceeds max length of {char_cap} chars")

        t0 = time.monotonic()
        with gen_lock:
            ex = get_extractor()
            label, notes, _raw, _ = ex.extract(req.narrative)
            attempts = 1
            if label is None:  # one retry; cheap insurance against transient glitches
                label, notes, _raw, _ = ex.extract(req.narrative)
                attempts = 2
            model_name = ex.name

        # Guarantee the API never emits a partial or schema-invalid label object.
        if label is not None:
            schema_errors = validate(label)
            if schema_errors:
                notes = list(notes or []) + schema_errors
                label = None

        ms = int((time.monotonic() - t0) * 1000)
        rec = {
            "request_id": req_id,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "complaint_id": req.complaint_id,
            "received": req.received,
            "input_words": len(req.narrative.split()),
            "latency_ms": ms,
            "attempts": attempts,
            "valid": label is not None,
            "label": label,
            "notes": notes,
            "model": model_name,
        }
        with log_lock:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        return JSONResponse(
            content={
                "label": label,
                "valid": label is not None,
                "notes": notes,
                "latency_ms": ms,
                "request_id": req_id,
            },
            headers={"X-Request-ID": req_id},
        )

    return app


app = create_app()
