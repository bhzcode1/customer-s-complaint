"""Phase 8: production-hardened HTTP service for complaint extraction.

POST /extract (alias /api/v1/extract)
  {"narrative": "...", "complaint_id": optional, "received": optional ISO date}
  -> {"label": {...} | null, "valid": bool, "notes": [...], "latency_ms": int, "request_id": str}
GET  /health        -> {"status": "ok", "model": "..."}          (liveness, always public)
GET  /ready         -> {"status": "ready" | "not_ready", ...}     (readiness, public)
GET  /api/v1/schema -> label vocabulary and public limits        (no secrets)
GET  /              -> bundled web UI (web/index.html)
GET  /docs          -> OpenAPI UI only when DOCS_ENABLED=1

Production controls (all stdlib + FastAPI, no extra dependencies):
- Input validation: non-empty stripped narrative, configurable max length (MAX_INPUT_CHARS=20000).
- Request body size limit enforced even without/lied-about Content-Length (MAX_BODY_BYTES=262144).
- API-key auth: API_KEY (single) or API_KEYS (comma-separated for rotation), constant-time compare.
- Per-client sliding-window rate limiting (RATE_LIMIT_PER_MIN=60; 0 disables) with key eviction.
  Failed logins have their own budget, so they cannot lock out valid keys on a shared IP.
- Bounded inference queue (MAX_QUEUE=8 waiting requests); extra requests get an immediate 503.
- Explicit CORS allow-list (CORS_ORIGINS, comma-separated; wildcard rejected; off by default).
- Security headers on every response (nosniff, DENY framing, no-referrer, CSP, no-store).
- Startup validation for numeric limits, API-key configuration, model paths and log paths.
- Safe error handling: unhandled errors return clean JSON with request_id (no tracebacks).
- Every response receives an X-Request-ID header for tracing validation and HTTP errors.
- Schema guarantee: every returned non-null label is re-validated against label.schema.validate().
- Thread-safe append-only JSONL request log for drift monitoring (REQUEST_LOG), size-rotated
  (LOG_MAX_BYTES=50000000, 0 disables). The raw narrative is never written to the log.
- Eager model load on startup when MODEL_DIR is set (EAGER_LOAD=0 restores lazy loading).
- LOCAL_MODE=1 (set by the local installer, never by Docker) marks a personal install: only requests
  addressed to localhost are answered, so other websites cannot reach it through DNS rebinding.
- DEMO_MODE=1 swaps in the deterministic rule-based extractor so the UI works without a model.

Run:  MODEL_DIR=models/qwen7b_student_05b_balanced/merged uv run --group ml uvicorn serve.app:app --port 8000
"""

import hmac
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, Header, HTTPException
from fastapi import Request as FastAPIRequest
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

ROOT = Path(__file__).parent.parent
WEB_DIR = ROOT / "web"
sys.path.insert(0, str(ROOT / "label"))
from schema import FIELDS, ISSUES, PRODUCT_GROUPS, RESOLUTIONS, validate  # noqa: E402

APP_VERSION = "1.2.0"
LOG = Path(os.environ.get("REQUEST_LOG", ROOT / "data" / "logs" / "requests.jsonl"))
MAX_REQUEST_CHARS = 20_000
# 256 KiB: enough for 20,000 astral characters JSON-escaped by ASCII-only clients
# (20,000 * 12 bytes = 240,000) plus envelope overhead.
DEFAULT_MAX_BODY_BYTES = 262_144
DEFAULT_LOG_MAX_BYTES = 50_000_000
DEFAULT_QUEUE_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_QUEUE = 8
# Each waiting request holds one of Starlette's 40 worker threads; stay well below that so
# static files and new requests always find a free thread.
MAX_QUEUE_LIMIT = 32
EXTRACT_PATHS = ("/extract", "/api/v1/extract")
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{8,64}$")
# Model notes are untrusted output: normalise to bounded, UTF-8-safe strings so they can
# never crash JSON encoding/logging or bloat the log/response.
MAX_NOTES = 20
MAX_NOTE_CHARS = 500

STRICT_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'self'"
)
# FastAPI's Swagger/ReDoc pages load assets from jsdelivr and use inline bootstrapping.
DOCS_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; img-src 'self' data: https://fastapi.tiangolo.com; "
    "font-src 'self' https://cdn.jsdelivr.net; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)


def _validate_integer(name: str, value: int, minimum: int, maximum: int | None = None) -> int:
    bounds = f"at least {minimum}" if maximum is None else f"between {minimum} and {maximum}"
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer {bounds}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be an integer {bounds}")
    return value


def _int_env(name: str, default: int, minimum: int, maximum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    return _validate_integer(name, value, minimum, maximum)


def _validate_number(name: str, value: float, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be a finite number at least {minimum}")
    return float(value)


def _float_env(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    return _validate_number(name, value, minimum)


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be one of 0/1/true/false/yes/no/on/off")


def _clean_text(value) -> str:
    """Coerce untrusted model/error values into a plain UTF-8-safe string."""
    try:
        text = value if isinstance(value, str) else str(value)
    except Exception:  # a broken __str__ must not take the request down
        text = f"<unprintable {type(value).__name__}>"
    return text.encode("utf-8", "replace").decode("utf-8")


def _normalise_notes(notes) -> list[str]:
    """Always return a bounded list of UTF-8-safe strings, whatever the model returned."""
    if notes is None:
        items = []
    elif isinstance(notes, (list, tuple)):
        items = list(notes)
    else:
        items = [notes]
    cleaned: list[str] = []
    for item in items[:MAX_NOTES]:
        text = _clean_text(item)
        if len(text) > MAX_NOTE_CHARS:
            text = text[:MAX_NOTE_CHARS] + "…"
        cleaned.append(text)
    if len(items) > MAX_NOTES:
        cleaned.append(f"… {len(items) - MAX_NOTES} more note(s) omitted")
    return cleaned


def _parse_cors_origins(raw: str) -> list[str]:
    origins: list[str] = []
    for item in raw.split(","):
        candidate = item.strip().rstrip("/")
        if not candidate:
            continue
        if candidate == "*":
            raise ValueError("CORS_ORIGINS must list explicit origins; '*' is not allowed")
        if any(ch.isspace() for ch in candidate):
            raise ValueError(f"CORS_ORIGINS contains an invalid origin: {item.strip()!r}")
        parsed = urlparse(candidate)
        try:
            parsed.port  # raises ValueError on a malformed port
        except ValueError as exc:
            raise ValueError(f"CORS_ORIGINS contains an invalid origin: {item.strip()!r}") from exc
        if (
            parsed.scheme not in {"http", "https", "chrome-extension", "moz-extension"}
            or not parsed.netloc
            or not parsed.hostname
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ValueError(f"CORS_ORIGINS contains an invalid origin: {item.strip()!r}")
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in origins:
            origins.append(origin)
    return origins


def _configured_api_keys(
    api_key: str | None,
    api_keys: list[str] | tuple[str, ...] | None,
) -> list[str]:
    if api_key is not None and api_keys is not None:
        raise ValueError("pass either api_key or api_keys, not both")
    if api_keys is not None:
        keys = list(api_keys)
        if not keys or any(not isinstance(k, str) or not k.strip() for k in keys):
            raise ValueError("API_KEYS must contain at least one non-blank key")
        return keys
    if api_key is not None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("API_KEY must be non-blank when configured; unset it to disable authentication")
        return [api_key]
    raw_multi = os.environ.get("API_KEYS")
    if raw_multi is not None:
        keys = [k.strip() for k in raw_multi.split(",") if k.strip()]
        if not keys:
            raise ValueError("API_KEYS must contain at least one non-blank key")
        return keys
    raw_single = os.environ.get("API_KEY")
    if raw_single is not None:
        if not raw_single.strip():
            raise ValueError("API_KEY must be non-blank when configured; unset it to disable authentication")
        return [raw_single]
    return []


DEFAULT_MAX_INPUT_CHARS = _int_env("MAX_INPUT_CHARS", MAX_REQUEST_CHARS, 1, MAX_REQUEST_CHARS)
DEFAULT_RATE_LIMIT_PER_MIN = _int_env("RATE_LIMIT_PER_MIN", 60, 0)
logger = logging.getLogger(__name__)


class ExtractionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    narrative: str = Field(..., min_length=1, description="Complaint narrative text")
    complaint_id: str | None = Field(default=None, max_length=128)
    received: str | None = Field(default=None, max_length=32)

    @field_validator("narrative")
    @classmethod
    def non_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("narrative must not be blank")
        if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in stripped):
            raise ValueError("narrative contains unsupported control characters")
        try:
            stripped.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("narrative must be valid UTF-8 text") from exc
        return stripped


class RateLimiter:
    """Thread-safe in-memory sliding-window rate limiter (per client IP).

    Stale client keys are evicted periodically so a spray of random IPs cannot grow the
    dictionary without bound. For multi-worker or multi-replica deployments put the limit
    in a shared store (reverse proxy or Redis) because each process keeps its own window.
    """

    _EVICT_EVERY = 1024

    def __init__(self, max_per_minute: int, window_seconds: float = 60.0):
        self.max_per_minute = max_per_minute
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._calls = 0

    def _evict_stale(self, cutoff: float) -> None:
        stale = [key for key, q in self._hits.items() if not q or q[-1] <= cutoff]
        for key in stale:
            del self._hits[key]

    def allow(self, key: str) -> tuple[bool, int]:
        """Returns (allowed, retry_after_seconds)."""
        if self.max_per_minute <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            self._calls += 1
            if self._calls % self._EVICT_EVERY == 0:
                self._evict_stale(cutoff)
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_per_minute:
                retry_after = max(1, int(self.window_seconds - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0

    def tracked_clients(self) -> int:
        with self._lock:
            return len(self._hits)


class HardeningMiddleware:
    """Outermost ASGI middleware: request IDs, security headers, no-store, body size cap."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_body_bytes: int,
        docs_enabled: bool = False,
        trust_request_id_header: bool = False,
    ):
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.docs_enabled = docs_enabled
        self.trust_request_id_header = trust_request_id_header

    def _headers_for(self, path: str) -> list[tuple[bytes, bytes]]:
        is_docs = self.docs_enabled and (
            path == "/docs" or path == "/redoc" or path == "/openapi.json" or path.startswith("/docs/")
        )
        csp = DOCS_CSP if is_docs else STRICT_CSP
        return [
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"no-referrer"),
            (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
            (b"cross-origin-opener-policy", b"same-origin"),
            (b"content-security-policy", csp.encode("ascii")),
        ]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "/")
        request_headers = Headers(scope=scope)
        req_id = ""
        if self.trust_request_id_header:
            candidate = request_headers.get("x-request-id")
            if candidate and REQUEST_ID_RE.match(candidate):
                req_id = candidate
        if not req_id:
            req_id = str(uuid.uuid4())
        state = scope.setdefault("state", {})
        state["request_id"] = req_id
        base_headers = [(b"x-request-id", req_id.encode("ascii"))] + self._headers_for(path)

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for key, value in base_headers:
                    headers.append(key.decode("ascii"), value.decode("ascii"))
                headers["Cache-Control"] = "no-store"
            await send(message)

        async def reject(status_code: int, detail: str, *, close: bool = False) -> None:
            response = JSONResponse(
                status_code=status_code,
                content={"detail": detail},
                headers={"Connection": "close"} if close else None,
            )
            await response(scope, receive, send_wrapper)

        if path in EXTRACT_PATHS and scope.get("method") == "POST":
            media_type = request_headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if not (media_type == "application/json" or media_type.endswith("+json")):
                await reject(415, "Content-Type must be application/json")
                return
            encoding = request_headers.get("content-encoding", "").strip().lower()
            if encoding and encoding != "identity":
                await reject(415, "unsupported Content-Encoding; send uncompressed JSON")
                return

        raw_length = request_headers.get("content-length")
        if raw_length is not None:
            try:
                declared = int(raw_length)
            except ValueError:
                await reject(400, "invalid Content-Length header")
                return
            if declared < 0:
                await reject(400, "invalid Content-Length header")
                return
            if declared > self.max_body_bytes:
                await reject(
                    413,
                    f"request body exceeds max size of {self.max_body_bytes} bytes",
                    close=True,
                )
                return

        app_receive = receive
        if scope.get("method") in {"POST", "PUT", "PATCH"}:
            # Buffer the request body ourselves (bounded) so chunked uploads without a
            # Content-Length header are capped too, instead of trusting the client header.
            chunks: list[bytes] = []
            total = 0
            disconnected = False
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    disconnected = True
                    break
                if message["type"] != "http.request":
                    continue
                chunk = message.get("body", b"")
                total += len(chunk)
                if total > self.max_body_bytes:
                    break
                chunks.append(chunk)
                if not message.get("more_body", False):
                    break
            if total > self.max_body_bytes:
                await reject(
                    413,
                    f"request body exceeds max size of {self.max_body_bytes} bytes",
                    close=True,
                )
                return
            if disconnected:
                await reject(400, "client disconnected")
                return
            buffered = b"".join(chunks)
            delivered = False

            async def app_receive() -> Message:
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": buffered, "more_body": False}
                return await receive()

        await self.app(scope, app_receive, send_wrapper)


def _append_log(path: Path, line: str, max_bytes: int) -> None:
    """Append one JSONL line, rotating to <name>.1 first when the cap would be exceeded."""
    if max_bytes > 0 and path.exists() and path.stat().st_size + len(line.encode("utf-8")) > max_bytes:
        os.replace(path, path.with_name(path.name + ".1"))
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)


def create_app(
    extractor=None,
    log_path=LOG,
    api_key: str | None = None,
    rate_limit_per_min: int | None = None,
    max_input_chars: int | None = None,
    api_keys: list[str] | None = None,
    cors_origins: list[str] | None = None,
    max_body_bytes: int | None = None,
    log_max_bytes: int | None = None,
    demo_mode: bool | None = None,
    eager_load: bool | None = None,
    docs_enabled: bool | None = None,
    queue_timeout_seconds: float | None = None,
    trust_request_id_header: bool | None = None,
    max_queue: int | None = None,
    local_mode: bool | None = None,
):
    """extractor: object with .extract(text) -> (label, notes, raw, seconds) and .name.
    Loaded from MODEL_DIR on first use when not given (tests pass a fake)."""
    configured_key = _configured_api_keys(api_key, api_keys)
    limit = _validate_integer(
        "RATE_LIMIT_PER_MIN",
        DEFAULT_RATE_LIMIT_PER_MIN if rate_limit_per_min is None else rate_limit_per_min,
        0,
    )
    char_cap = _validate_integer(
        "MAX_INPUT_CHARS",
        DEFAULT_MAX_INPUT_CHARS if max_input_chars is None else max_input_chars,
        1,
        MAX_REQUEST_CHARS,
    )
    body_cap = _int_env("MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES, 1, 10_000_000) \
        if max_body_bytes is None else _validate_integer("MAX_BODY_BYTES", max_body_bytes, 1, 10_000_000)
    if body_cap < 64:
        raise ValueError("MAX_BODY_BYTES must be at least 64")
    log_cap = _int_env("LOG_MAX_BYTES", DEFAULT_LOG_MAX_BYTES, 0) \
        if log_max_bytes is None else _validate_integer("LOG_MAX_BYTES", log_max_bytes, 0)
    demo = _bool_env("DEMO_MODE", False) if demo_mode is None else bool(demo_mode)
    eager = _bool_env("EAGER_LOAD", True) if eager_load is None else bool(eager_load)
    local = _bool_env("LOCAL_MODE", False) if local_mode is None else bool(local_mode)
    docs = _bool_env("DOCS_ENABLED", False) if docs_enabled is None else bool(docs_enabled)
    queue_timeout = (
        _float_env("QUEUE_TIMEOUT_SECONDS", DEFAULT_QUEUE_TIMEOUT_SECONDS, 0.0)
        if queue_timeout_seconds is None
        else _validate_number("QUEUE_TIMEOUT_SECONDS", queue_timeout_seconds, 0.0)
    )
    queue_cap = _int_env("MAX_QUEUE", DEFAULT_MAX_QUEUE, 0, MAX_QUEUE_LIMIT) \
        if max_queue is None else _validate_integer("MAX_QUEUE", max_queue, 0, MAX_QUEUE_LIMIT)
    trust_request_id = (
        _bool_env("TRUST_REQUEST_ID_HEADER", False)
        if trust_request_id_header is None
        else bool(trust_request_id_header)
    )

    if cors_origins is None:
        raw_origins = os.environ.get("CORS_ORIGINS", "")
        cors = _parse_cors_origins(raw_origins)
    else:
        cors = []
        for entry in cors_origins:
            if not isinstance(entry, str):
                raise ValueError("CORS_ORIGINS contains an invalid origin")
            parsed = _parse_cors_origins(entry)
            if not parsed:
                raise ValueError("CORS_ORIGINS contains an invalid origin")
            for origin in parsed:
                if origin not in cors:
                    cors.append(origin)

    configured_model_dir = os.environ.get("MODEL_DIR")
    if configured_model_dir is not None:
        if not configured_model_dir.strip():
            raise ValueError("MODEL_DIR must be non-blank when configured")
        configured_model_dir = str(Path(configured_model_dir).expanduser())
        if not Path(configured_model_dir).is_dir():
            raise ValueError("MODEL_DIR must point to an existing directory")
    int8_setting = os.environ.get("INT8", "0")
    if int8_setting not in {"0", "1"}:
        raise ValueError("INT8 must be 0 or 1")

    log_path = Path(log_path)
    if log_path.exists() and not log_path.is_file():
        raise ValueError("REQUEST_LOG must point to a file")
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"could not prepare request log directory: {log_path.parent}") from exc

    state = {"extractor": extractor}
    if state["extractor"] is None and demo:
        from serve.demo import RuleExtractor

        state["extractor"] = RuleExtractor()
        logger.warning("DEMO_MODE is enabled: serving the rule-based demo extractor, not the fine-tuned model")

    gen_lock = threading.Lock()   # one generation at a time: model is not thread-safe
    queue_slots = threading.BoundedSemaphore(queue_cap + 1)   # one running + queue_cap waiting
    log_lock = threading.Lock()   # prevent interleaved JSONL writes under concurrency
    limiter = RateLimiter(limit)
    failed_auth_limiter = RateLimiter(limit)   # separate, so bad keys never spend a valid client's budget

    def get_extractor(request_id: str):
        if state["extractor"] is None:
            if not configured_model_dir:
                raise HTTPException(status_code=503, detail="model is not configured")
            sys.path.insert(0, str(ROOT / "train"))
            try:
                from predict import Student

                state["extractor"] = Student(configured_model_dir, int8=int8_setting == "1")
            except Exception as exc:
                logger.exception("model initialization failed request_id=%s", request_id)
                raise HTTPException(status_code=503, detail="model could not be loaded") from exc
        return state["extractor"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if eager and state["extractor"] is None and configured_model_dir:
            try:
                get_extractor(str(uuid.uuid4()))
            except HTTPException:
                pass  # already logged; /ready stays 503 and /extract retries loading
        yield

    app = FastAPI(
        title="complaint-extraction",
        version=APP_VERSION,
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )

    if cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key"],
            expose_headers=["X-Request-ID", "Retry-After"],
            max_age=600,
        )
    if local:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"], www_redirect=False)
    app.add_middleware(
        HardeningMiddleware,
        max_body_bytes=body_cap,
        docs_enabled=docs,
        trust_request_id_header=trust_request_id,
    )

    def check_auth(x_api_key: str | None):
        if configured_key:
            # Compare bytes: hmac.compare_digest rejects non-ASCII str and a header decoded
            # as latin-1 (e.g. "café") must yield 401, never a 500.
            provided = (x_api_key or "").encode("utf-8")
            matched = False
            for expected in configured_key:
                # evaluate every key so timing does not depend on which key matched
                matched = hmac.compare_digest(provided, expected.encode("utf-8")) or matched
            if not x_api_key or not matched:
                raise HTTPException(status_code=401, detail="invalid or missing API key")

    def enforce_rate_limit(request: FastAPIRequest, bucket: RateLimiter):
        client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = bucket.allow(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="rate limit exceeded",
                headers={"Retry-After": str(retry_after)},
            )

    def runs_locally(request: FastAPIRequest) -> bool:
        """True only for a local install answering a browser on the same computer."""
        forwarded = any(h in request.headers for h in ("forwarded", "x-forwarded-for", "x-forwarded-host"))
        return local and not forwarded and request.client is not None and request.client.host == "127.0.0.1"

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: FastAPIRequest, exc: RequestValidationError):
        # Never echo raw request values back (they can be huge or contain lone surrogates
        # that crash JSON encoding); return compact, safe field errors instead.
        details = []
        for error in exc.errors():
            loc = [str(part) for part in error.get("loc", ()) if part != "body"]
            details.append({
                "loc": ".".join(loc) or "body",
                "msg": str(error.get("msg", "invalid value")),
                "type": str(error.get("type", "value_error")),
            })
        return JSONResponse(
            status_code=422,
            content={"detail": details, "request_id": getattr(request.state, "request_id", None)},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: FastAPIRequest, exc: Exception):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        logger.exception("unhandled request error request_id=%s", req_id)
        return JSONResponse(
            status_code=500,
            content={"error": "internal server error", "request_id": req_id},
            headers={
                "X-Request-ID": req_id,
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
                "Cross-Origin-Opener-Policy": "same-origin",
                "Content-Security-Policy": STRICT_CSP,
                "Cache-Control": "no-store",
            },
        )

    # async: answered on the event loop, so they respond even when every worker thread is busy.
    @app.get("/health")
    async def health():
        ex = state["extractor"]
        return {"status": "ok", "model": ex.name if ex else configured_model_dir or "not loaded"}

    @app.get("/ready")
    async def ready():
        ex = state["extractor"]
        if ex is not None:
            return {"status": "ready", "loaded": True}
        return JSONResponse(status_code=503, content={"status": "not_ready", "loaded": False})

    @app.get("/api/v1/schema")
    async def schema_info(request: FastAPIRequest):
        ex = state["extractor"]
        return {
            "version": APP_VERSION,
            "fields": FIELDS,
            "product_groups": PRODUCT_GROUPS,
            "issues": list(ISSUES),
            "resolutions": list(RESOLUTIONS),
            "max_input_chars": char_cap,
            "requests_per_minute": limit,
            "queue_timeout_seconds": queue_timeout,
            "max_queue": queue_cap,
            "max_body_bytes": body_cap,
            "api_key_required": bool(configured_key),
            "model": ex.name if ex else None,
            "demo_mode": demo,
            "runs_locally": runs_locally(request),
        }

    def run_extract(
        req: ExtractionRequest,
        request: FastAPIRequest,
        x_api_key: str | None,
    ):
        req_id = request.state.request_id
        try:
            check_auth(x_api_key)
        except HTTPException:
            enforce_rate_limit(request, failed_auth_limiter)   # 429 once the failure budget is spent
            raise
        enforce_rate_limit(request, limiter)

        if len(req.narrative) > char_cap:
            raise HTTPException(status_code=413, detail=f"narrative exceeds max length of {char_cap} chars")

        if not queue_slots.acquire(blocking=False):
            logger.warning("inference queue full request_id=%s max_queue=%s", req_id, queue_cap)
            raise HTTPException(
                status_code=503,
                detail="service busy, try again shortly",
                headers={"Retry-After": "1"},
            )
        try:
            return run_inference(req, req_id)
        finally:
            queue_slots.release()

    def run_inference(req: ExtractionRequest, req_id: str):
        t0 = time.monotonic()
        acquired = gen_lock.acquire(timeout=queue_timeout) if queue_timeout > 0 else gen_lock.acquire()
        if not acquired:
            logger.warning("inference queue timeout request_id=%s queue_timeout_s=%s", req_id, queue_timeout)
            raise HTTPException(
                status_code=503,
                detail="service busy, try again shortly",
                headers={"Retry-After": "1"},
            )
        try:
            t_infer = time.monotonic()
            ex = get_extractor(req_id)
            label, notes, _raw, _ = ex.extract(req.narrative)
            attempts = 1
            if label is None:  # one retry; cheap insurance against transient glitches
                label, notes, _raw, _ = ex.extract(req.narrative)
                attempts = 2
            model_name = ex.name
        finally:
            gen_lock.release()
        queue_ms = int((t_infer - t0) * 1000)

        # Notes are untrusted model output: normalise before they touch the log or response.
        notes = _normalise_notes(notes)

        # Guarantee the API never emits a partial or schema-invalid label object.
        if label is not None:
            schema_errors = validate(label)
            if not schema_errors:
                try:
                    # Round-trip to plain JSON types; catches lone surrogates (UnicodeEncodeError),
                    # non-finite numbers and non-serialisable objects the schema check cannot see.
                    encoded = json.dumps(label, ensure_ascii=False, allow_nan=False).encode("utf-8")
                    label = json.loads(encoded)
                except (TypeError, ValueError, UnicodeEncodeError):
                    schema_errors = ["label is not valid JSON-encodable UTF-8 data"]
                    label = None
            if schema_errors:
                notes = _normalise_notes(notes + schema_errors)
                label = None

        ms = int((time.monotonic() - t0) * 1000)
        rec = {
            "request_id": req_id,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "complaint_id": req.complaint_id,
            "received": req.received,
            "input_words": len(req.narrative.split()),
            "queue_ms": queue_ms,
            "latency_ms": ms,
            "attempts": attempts,
            "valid": label is not None,
            "label": label,
            "notes": notes,
            "model": model_name,
        }
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with log_lock:
            try:
                _append_log(log_path, line, log_cap)
            except (OSError, UnicodeError):
                logger.exception("could not write request log request_id=%s", req_id)

        return JSONResponse(
            content={
                "label": label,
                "valid": label is not None,
                "notes": notes,
                "latency_ms": ms,
                "request_id": req_id,
            },
        )

    async def method_not_allowed():
        raise HTTPException(status_code=405, detail="method not allowed", headers={"Allow": "POST"})

    for route_path in EXTRACT_PATHS:
        app.add_api_route(
            route_path,
            method_not_allowed,
            methods=["GET", "HEAD", "PUT", "PATCH", "DELETE", "OPTIONS"],
            include_in_schema=False,
        )

    @app.post("/extract")
    @app.post("/api/v1/extract")
    def extract(
        req: ExtractionRequest,
        request: FastAPIRequest,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ):
        return run_extract(req, request, x_api_key)

    if WEB_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

    return app


app = create_app()
