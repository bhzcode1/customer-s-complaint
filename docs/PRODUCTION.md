# Production readiness review & operations guide

This document records what was assessed, what was changed to make the project usable and
deployable beyond a research repo, and the risks that remain.

## 1. Assessment: what was there vs. what production needs

| Area | Before | After |
|---|---|---|
| **Serving** | FastAPI `/extract`, `/health`, `/ready`; lazy model load; API-key auth; in-memory rate limit; JSONL request log; fail-fast config checks (uncommitted hardening work). | All kept and extended; added `/api/v1/extract` alias, `/api/v1/schema`, model eager-load at startup, log rotation, key rotation, body-size cap, CORS allow-list, security headers. |
| **End-user access** | `curl` only; Swagger docs exposed by default. | Embedded web UI at `/` (single-page, no build step, CSP-safe), Manifest V3 browser extension in `extension/`, `DEMO_MODE=1` for trying the UI/API without a model. Swagger at `/docs` is opt-in (`DOCS_ENABLED=1`). |
| **Browser security** | No security headers, no CORS policy, no CSP. | Strict CSP (`default-src 'self'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, `Cross-Origin-Opener-Policy`, `Cache-Control: no-store`, `X-Request-ID` on every response including errors. CORS is off unless `CORS_ORIGINS` lists explicit origins; `*` is rejected. |
| **Abuse / DoS controls** | Pydantic `max_length` per field; requests per minute per client IP. | Raw request body capped at `MAX_BODY_BYTES` before parsing, including chunked uploads without `Content-Length`; narrative length enforced against `MAX_INPUT_CHARS`; rate limiter evicts stale client keys so random-IP sprays cannot grow memory without bound. |
| **Secrets & config** | Invalid `RATE_LIMIT_PER_MIN`, `API_KEY=" "`, missing `MODEL_DIR` etc. failed at startup. | All settings validated with clear messages (`_int_env`, `_bool_env`, `_parse_cors_origins`); `API_KEYS` supports key rotation without downtime; `.env` and `.env.*` are git-ignored, `.env.example` documents every variable. |
| **Model lifecycle** | Model loaded on first `/extract`; `/ready` stayed 503 until the first request happened. | `EAGER_LOAD=1` (default) loads the model in the FastAPI lifespan, so `/ready` reflects real readiness before traffic arrives. Load failures are logged with `request_id` and return `503`; `EAGER_LOAD=0` restores lazy loading. `DEMO_MODE=1` swaps in the deterministic rules baseline and logs a warning. |
| **Privacy & logging** | JSONL request log held labels, latency, validity; no narrative. | Same fields (narrative never written); log size-rotated at `LOG_MAX_BYTES` (`requests.jsonl` → `requests.jsonl.1`); log-write failure is logged but does not fail the user request. |
| **Deployment** | Single non-root `Dockerfile` with healthcheck. | Dockerfile also ships `web/`; `compose.yaml` runs read-only root FS, `cap_drop: ALL`, `no-new-privileges`, tmpfs `/tmp`, read-only model mount, logs volume, loopback-only port binding, requires `API_KEY`; `Makefile` for common tasks; CI validates extension/web assets in addition to ruff + pytest. |
| **Tests** | 44 tests. | 72 new tests (116 total): `tests/test_production.py` (headers, CSP, CORS, API-key rotation, body limits, log rotation/no-narrative, limiter eviction, demo mode, eager load, web/extension assets), `tests/test_edge_cases.py` (boundary lengths, Unicode/astral payloads, lone surrogates, control chars, extra fields, 415/405/413/422 matrix, static traversal, non-finite model outputs, non-ASCII API key, notes/label encoding guards, flaky-model retry, queue timeout, concurrency, failed-auth budget, request-ID trust, log failure, slow model vs liveness) and `tests/test_deploy_config.py` (Dockerfile, compose, `.env.example`, ignore files, Makefile, CI workflow, smoke script). |
| **Adversarial hardening** | Validation errors echoed raw inputs (including lone surrogates that crashed JSON encoding → 500); non-finite model amounts passed schema validation; a non-ASCII `X-API-Key` header crashed constant-time comparison → 500; model notes could be non-serialisable/NaN/lone-surrogate → 500 after inference; `complaint_id`/`received` controls, negative `Content-Length`, and CORS origins with whitespace/bad ports were not rejected. | Custom `RequestValidationError` handler returns compact `{loc, msg, type}` errors plus `request_id` and never reflects input; narrative rejects lone surrogates and C0 control chars other than `\n\r\t`; schema rejects NaN/±Infinity; labels are JSON/UTF-8 round-tripped before being returned; notes are coerced to a bounded list (≤20) of UTF-8-safe strings (≤500 chars); API keys are compared as bytes so non-ASCII headers return `401`; unknown JSON fields are rejected (`extra="forbid"`); `/extract` requires `application/json` (or `+json`) with no content-encoding; wrong methods return `405` with `Allow`; negative/malformed `Content-Length` → `400`; oversize bodies → `413` with `Connection: close`; bounded inference queue returns `503` + `Retry-After`; failed auth has its own rate-limit budget, separate from valid clients; the `500` handler carries the full security-header set; CORS origins are validated for scheme/host/port/whitespace. Trusted proxy `X-Request-ID` is opt-in (`TRUST_REQUEST_ID_HEADER`, default off). |
| **Deployment & CI** | Dockerfile only; no compose file, env template, smoke test or Docker CI job; image healthcheck used `/health` (liveness) so a container with a broken model was reported healthy. | `Dockerfile` healthcheck now probes `/ready`; `compose.yaml` maps `MODEL_PATH` → `/models/merged` matching `MODEL_DIR`, passes `DEMO_MODE` through, requires a non-empty `API_KEY` (`.env.example` ships an empty `API_KEY=`), and runs read-only with dropped capabilities. `scripts/smoke_test.py` (stdlib only) performs 45 end-to-end HTTP checks. The image installs locked dependencies with CPU-only PyTorch (`--torch-backend cpu`, CUDA/nvidia/triton packages excluded) instead of multi-GB CUDA wheels. CI now has a `docker` job that validates compose, builds the image, and runs the smoke test against the container with auth and docs disabled. |

## 2. Ways to use it

### A. Web UI (easiest)

```bash
# Try it with no model download (rule-based demo extractor):
DEMO_MODE=1 uv run --group ml uvicorn serve.app:app --host 127.0.0.1 --port 8000
# or simply:
make run-demo
```

Open <http://127.0.0.1:8000/>. The page is served by the same FastAPI process, so it needs
no CORS setup. If the server sets `API_KEY`, the UI opens the API-key panel automatically;
the key is kept in `sessionStorage` for that tab and sent as `X-API-Key`.

With a real model:

```bash
MODEL_DIR=models/qwen7b_student_05b_balanced/merged uv run --group ml uvicorn serve.app:app --host 127.0.0.1 --port 8000
# or: MODEL_DIR=models/qwen7b_student_05b_balanced/merged make run
```

### B. Browser extension (Chrome / Edge, Manifest V3)

See [`extension/README.md`](../extension/README.md). Short version: start the service, open
`chrome://extensions` → Developer mode → **Load unpacked** → `extension/`. In the popup's ⚙
settings set the Service URL and API key. Default host permissions are only `localhost` /
`127.0.0.1`; a custom HTTPS server triggers a one-time per-host permission prompt, so the
extension never gets broad host access up front.

### C. API

```bash
curl -s http://127.0.0.1:8000/api/v1/extract \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"narrative": "I was charged an unexpected $350 interest fee by Citi and want a refund."}'
```

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /extract` and `POST /api/v1/extract` | `X-API-Key` when configured | Extract the six fields. Never returns a partial label (`label: null`, `valid: false`, `notes` explain why). |
| `GET /api/v1/schema` | public | Field vocabulary, limits, whether auth is required, model name. No secrets. |
| `GET /health` | public | Liveness, always `200` while the process is up. |
| `GET /ready` | public | `200` only after the model (or demo extractor) is available; `503` otherwise. |
| `GET /` | public | Bundled web UI. |
| `GET /docs`, `/openapi.json` | public | Only when `DOCS_ENABLED=1`. |

Error format: `{"detail": ...}` for 4xx and `{"error": "internal server error", "request_id": ...}`
for 5xx. Request-schema errors (422) are returned as
`{"detail": [{"loc": "narrative", "msg": "...", "type": "..."}], "request_id": ...}` and never
echo the submitted text. Every response carries `X-Request-ID`. Status codes: `401` bad/missing
key, `405` wrong method (`Allow: POST`), `413` body over `MAX_BODY_BYTES` or narrative over
`MAX_INPUT_CHARS`, `415` non-JSON `Content-Type` or compressed body, `422` schema error,
`429` rate limit (`Retry-After`), `503` queue full (`MAX_QUEUE`) or model busy past `QUEUE_TIMEOUT_SECONDS` (`Retry-After: 1`)
or model unavailable.

### D. Docker Compose

```bash
cp .env.example .env
# edit .env:
#   API_KEY=<output of: python -c "import secrets; print(secrets.token_urlsafe(32))">
#   and either MODEL_PATH=./path/to/merged-model (default: ./models/qwen7b_student_05b_balanced/merged)
#   or DEMO_MODE=1 for a no-model trial. compose refuses to start with an empty API_KEY.
mkdir -p data/logs
docker compose up --build -d
curl -s http://127.0.0.1:8000/ready
make smoke API_KEY="$API_KEY"     # 44 end-to-end HTTP checks (45 with --expect-docs-disabled)
```

`docker compose` maps the host directory `MODEL_PATH` read-only onto the container path
`/models/merged` (the image's `MODEL_DIR`). The image healthcheck probes `/ready`, so a
container whose model failed to load is marked unhealthy instead of healthy. Compose publishes
the port on `127.0.0.1` only. For remote users, terminate TLS in front of it (Caddy or nginx)
and do not expose uvicorn directly.

## 3. Security deployment recipe

1. **Generate a strong key**: `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
   Set `API_KEY` (single) or `API_KEYS=old,new` for zero-downtime rotation. Leave it unset
   only for loopback/local use; without a key the API is open to anyone who can reach it.
2. **Terminate TLS** at a reverse proxy. Minimal Caddy example:

   ```caddy
   complaints.example.com {
       reverse_proxy 127.0.0.1:8000 {
           header_up X-Request-ID {http.request.uuid}
       }
       request_body {
           max_size 256KB
       }
   }
   ```

   With nginx, add a `limit_req_zone` for a second, proxy-level rate limit. When behind a
   proxy, run uvicorn with `--proxy-headers --forwarded-allow-ips=<proxy-ip>` so
   `request.client.host` (used for rate limiting) is the real client, not the proxy. To
   reuse the proxy's `X-Request-ID` instead of generating one per request, set
   `TRUST_REQUEST_ID_HEADER=1` (only when the proxy sanitizes/injects that header).
3. **CORS**: same-origin web UI needs nothing. If you call the API from another origin
   (e.g. an extension you distribute with a known ID), set
   `CORS_ORIGINS=chrome-extension://<id>` or `https://your-frontend.example.com`.
   Wildcards are refused by configuration validation.
4. **Rate limiting is per process and in memory.** Run one worker (compose default) or add
   a shared limiter at the reverse proxy when scaling out. `RATE_LIMIT_PER_MIN=0` disables
   the built-in limiter (not recommended on a public endpoint). Requests rejected before the
   handler (wrong method, 415, 413, 422) do not consume the in-app budget; use the proxy
   limiter to cover those too.
5. **Timeouts and tracing**: inference is serialized behind one lock. `QUEUE_TIMEOUT_SECONDS`
   (default 30, `0` = wait forever) bounds how long a request waits before `503`.
   `MAX_QUEUE` (default 8) bounds how many wait; extra requests get `503` immediately.
   `TRUST_REQUEST_ID_HEADER=1` makes the service reuse a valid client/proxy `X-Request-ID`
   (8–64 chars of `[A-Za-z0-9._:-]`); leave it `0` unless a trusted proxy sanitizes it,
   otherwise it is always ignored and a fresh UUID is generated.
5. **Privacy**: the raw narrative is never written to the request log, only word count,
   labels, notes, latency, validity, model name and IDs. Fields such as `company` and
   `amount_in_dispute` still describe the complaint — treat the JSONL log as sensitive data
   and restrict access/retention. Logs rotate to a single `.1` backup; ship them off-host
   with logrotate/fluentbit if you need history. Never paste real PII into a public demo.
6. **Docs**: keep `DOCS_ENABLED=0` on the public internet; use `/api/v1/schema` for clients.
7. **Container**: compose already sets read-only root FS, drops all capabilities,
   `no-new-privileges`, tmpfs `/tmp`, read-only model bind mount and non-root `appuser`.
   Ensure `data/logs` is writable by the container user (`chown 1000:1000 data/logs` on
   Linux if needed).
8. **Model updates**: replace the model directory, restart the service, wait for
   `/ready == 200`, then run the drift monitor (below). `/ready` returns `503` while the
   model is loading or if loading failed.

## 4. Monitoring & operations

```bash
# End-to-end HTTP smoke test against any deployment (stdlib only, no repo deps needed):
python scripts/smoke_test.py --base-url https://complaints.example.com \
  --api-key "$API_KEY" --wait 30 --expect-docs-disabled

# Drift report from the request log (same command as the README):
uv run --group ml python monitor/drift.py --log data/logs/requests.jsonl \
  --ref-accuracy 0.605 --json-out reports/drift_summary.json

# Smoke checks:
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready
curl -fsS http://127.0.0.1:8000/api/v1/schema
```

`scripts/smoke_test.py` exits non-zero on the first failed check and covers: `/health`,
`/ready`, `/api/v1/schema`, the bundled web UI and its static assets, security headers, docs
hidden when requested, 405/415/413/422 guards, 401 without/with a wrong key (when auth is
enabled), extract `request_id == X-Request-ID`, and a successful six-field extraction.

The service logs unhandled errors and model-load failures with the matching `request_id`;
give users that ID for support. Access logs are emitted by uvicorn (paths only; narratives
are in request bodies and are not logged).

## 5. Residual risks and honest limits

- **Model quality is the biggest product risk.** On the 200-row gold set the balanced 0.5B
  student reaches 53.0% on `issue` (macro-F1 0.404) and 60.0% on `requested_resolution`
  (macro-F1 0.349), up from 36.7% / 37.2% with the original 500-example model. Treat outputs
  as assistive suggestions that need review, not decisions. The gold set is model-labelled
  (199/200 by Claude), not human ground truth, and the same-period evaluation caveat in the
  README still applies.
- **`DEMO_MODE=1` is the keyword baseline**, not the fine-tuned model. It exists for UI/API
  trials and must not be used for real extraction; `/health` reports
  `rules-demo (not the fine-tuned model)` so it is visible.
- **No user accounts / multi-tenancy / per-key quotas.** Authentication is a shared API key;
  the rate limit is per client IP, not per key. Add auth at the proxy or an API gateway if
  you need per-user controls.
- **Rate limiter is per process and in-memory** (resets on restart; single-worker only).
- **Inference is serialized** behind one model lock; one request runs at a time per worker.
  Plan capacity with the benchmark numbers in the README (p50 ~1.24 s on Apple MPS, ~6 s on
  a 2-core CPU for the 135M pilot, ~20 s for the 0.5B model in the CPU Docker container on a
  Mac).
- **No built-in TLS.** Always use a reverse proxy for remote access.
- **Extension is load-unpacked only.** It is not published to the Chrome Web Store/Edge
  Add-ons; store publication needs review, listing assets and a privacy policy. The API key
  is stored in `chrome.storage.local` (plain text in the browser profile) — anyone with
  access to that profile can read it, as with any extension secret.
- **Container validation.** `docker build` and `docker compose up` were executed on Docker
  Desktop (macOS arm64): the healthcheck reached `healthy`, the container
  user/mounts/read-only/capability settings were verified, and all 45 smoke checks passed
  against the container with `DEMO_MODE=1`. The real balanced model was also mounted
  read-only (`DEMO_MODE=0`, weights are not stored in the repository): `/ready` returned 200,
  44 local smoke checks passed, and a sample extraction took ~20 s on CPU. CI builds on amd64
  and runs the demo smoke test. Validate load time, memory and latency on the deployment host
  before routing production traffic.
- **`data/` preprocessing scripts** still expect the full CFPB download; Hashing/duckdb
  steps are unchanged research code.

## 6. Verification performed

- `python -m pytest -q` → **116 passed** (`tests/test_serve.py`, `tests/test_production.py`,
  `tests/test_edge_cases.py`, `tests/test_deploy_config.py`, plus the original 44 tests).
- `ruff check label train serve monitor eval tests scripts` → all checks passed.
- `deno lint web/app.js extension/popup.js` → clean; JS syntax check passed.
- `scripts/smoke_test.py --base-url http://127.0.0.1:8013 --api-key smoke-secret --wait 10
  --expect-docs-disabled` against a live `uvicorn` (DEMO_MODE=1, DOCS_ENABLED=0) → **OK: 45
  smoke checks passed**, zero tracebacks in the server log.
- Live smoke runs of the demo server via `uvicorn` + curl:
  - Public endpoints: `/`, `/app.js`, `/styles.css`, `/favicon.svg`, `/health`, `/ready`,
    `/api/v1/schema` → 200; `/docs` → 404 with `DOCS_ENABLED=0`; security headers and
    `X-Request-ID` present on HTML and JSON responses.
  - With `API_KEY=secret`: no/wrong key → 401, non-ASCII key (`café`) → 401, valid key → 200,
    `text/plain` → 415, `GET /extract` → 405 with `Allow: POST`, 300 KB body → 413,
    extra JSON field → 422 without echo, 20,000-char narrative → 200, 20,001 → 413.
  - No tracebacks / 500s in the server log for any of the above.
- `compose.yaml` parsed as valid YAML (`services: api`) and file wiring is covered by
  `tests/test_deploy_config.py`.
- Docker (Docker Desktop 29.10.2 / Compose v5.8.1, macOS arm64):
  - `docker build` succeeded in 134 s; final image 2.16 GB; `torch 2.15.0+cpu`, `cuda
    False`, and no nvidia/cuda/triton packages installed.
  - CI-equivalent `docker run` (DEMO_MODE=1, API_KEY, DOCS_ENABLED=0) → `scripts/smoke_test.py
    --wait 60 --expect-docs-disabled` → **OK: 45 smoke checks passed**.
  - `API_KEY=... docker compose config -q` → OK; without `API_KEY` → fails with the required
    variable error. `docker compose up -d --no-build` (DEMO_MODE=1) → healthcheck reached
    `healthy`, smoke test 45/45 passed, `ReadonlyRootfs=True`, `CapDrop=['ALL']`,
    `no-new-privileges`, user `appuser`, `/models/merged` read-only, `/data/logs` writable and
    `requests.jsonl` written on the host. `docker compose down` cleaned up.
  - `scripts/smoke_test.py` also runs on system Python 3.9 (stdlib only,
    `from __future__ import annotations`).
- Extension manifest JSON, icon PNGs, and popup/web HTML/CSS/JS static checks are covered
  by tests and CI.
