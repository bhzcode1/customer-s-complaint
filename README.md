# Resolvly: Complaint Extraction API

Turn free-text US consumer financial complaints into six validated JSON fields, using a small fine-tuned LLM served behind a hardened FastAPI service.

[![CI](https://github.com/bhzcode1/resolvly/actions/workflows/ci.yml/badge.svg)](https://github.com/bhzcode1/resolvly/actions/workflows/ci.yml)

## Install locally

Resolvly runs the real model on your own computer. Nothing you paste is sent over the internet, and there
is no account or API key.

**macOS and Linux** (in Terminal)

```bash
git clone https://github.com/bhzcode1/resolvly.git
cd resolvly
./resolvly install
```

**Windows** (in PowerShell)

```powershell
git clone https://github.com/bhzcode1/resolvly.git
cd resolvly
.\resolvly.cmd install
```

No git? Choose **Code > Download ZIP** on GitHub, unzip it, and run the last command in that folder.

The installer checks your computer, asks before installing [uv](https://docs.astral.sh/uv/) (which manages
Python), downloads the packages and the model (1.0 GB), and opens <http://127.0.0.1:8000/>. Keep its window
open while you use the app, and press **Ctrl+C** to stop.

| Later | macOS and Linux | Windows |
|---|---|---|
| Start | `./resolvly start` | `.\resolvly.cmd start` |
| Update (git copies only) | `./resolvly update` | `.\resolvly.cmd update` |
| Uninstall (asks before deleting) | `./resolvly uninstall` | `.\resolvly.cmd uninstall` |

### Requirements

| | Real model | Demo mode |
|---|---|---|
| macOS | Apple silicon, macOS 14 or later | any recent Mac |
| Windows | 64-bit, Intel or AMD | 64-bit |
| Linux | 64-bit Intel, AMD or ARM, glibc 2.28 or later | 64-bit |
| Memory | 4 GB minimum, 8 GB recommended | 1 GB |
| Free disk space | about 4.5 GB | about 1 GB |

**Demo mode** skips the model download: `./resolvly install --demo`. Its answers come from **simple keyword
rules, not the trained model**, and the page says so. Switch later with `./resolvly install --model`.

Linux installs CPU-only PyTorch. With an NVIDIA GPU, add `--cuda` to download the multi-GB CUDA packages.

### Troubleshooting

| Problem | What to do |
|---|---|
| `port 8000 is already used` | Close the other program, or run `./resolvly start --port 8001`. |
| The download stopped | Run `./resolvly install` again. It continues where it stopped. |
| `failed its SHA-256 check` | The bad file was deleted. Try again, on another network if it repeats. |
| `not enough disk space` or memory | Free some space, or use `--demo`. |
| `another download ... is already running` | Another installer window is open. Let it finish. |
| The service stopped or will not start | Read `.local/logs/server.log`. |
| `permission denied: ./resolvly` (ZIP copies) | Run `sh resolvly install`. |

Everything is stored inside the project folder: `.local/` holds the packages, settings and a request log (the
answers, never the complaint text), and `models/` holds the model. An existing `.env` is never read or changed.
To download only the model, run `make download-model` or `python3 scripts/download_model.py`.

---

## What it returns

```json
{
  "product_group": "credit_card",
  "issue": "fees_interest",
  "company": "Citi",
  "amount_in_dispute": 35.0,
  "contacted_company_first": true,
  "requested_resolution": "refund"
}
```

The service ships with three clients backed by the same validated API:

| Client | Location | Best for |
|---|---|---|
| **Web UI** | served at `http://127.0.0.1:8000/` | Trying it out, manual review, internal tools |
| **Browser extension** (Chrome / Edge, Manifest V3) | [`extension/`](extension/README.md) | Extracting while reading a complaint in the browser |
| **HTTP API** | `POST /api/v1/extract` | Integrating with your own apps and scripts |

## Features

- **Validated output** — every non-null label is re-checked against the shared schema; the API never returns a partial label.
- **No narrative leakage** — request logs record metadata, labels, latency and validity, never the raw complaint text.
- **Production controls** — API-key auth (`API_KEY` / `API_KEYS` rotation), per-client rate limiting, request-body cap, JSON-only input, strict security headers, optional CORS allow-list, request IDs, log rotation and bounded inference queue.
- **Two serving modes** — local fine-tuned model from `MODEL_DIR`, or `DEMO_MODE=1` for a zero-model rule-based trial.
- **Hardened Docker deployment** — non-root user, read-only root filesystem, all capabilities dropped, `no-new-privileges`, read-only model mount, loopback-only port, `/ready` healthcheck, CPU-only PyTorch image (~2.2 GB).
- **Ready to operate** — `/health` and `/ready` probes, standalone smoke test, drift monitoring, CI that lints, tests and builds/smoke-tests the container.

---

## Run with Docker

For servers, or if you prefer containers. To use the real model, run `make download-model` first and set
`MODEL_PATH=./models/resolvly-complaint-0.5b` in `.env`.

**Prerequisites:** Docker Engine / Docker Desktop with Compose v2.

```bash
# 1. Create your environment file
cp .env.example .env
```

Edit `.env` and set at least:

```bash
API_KEY=<generate one: python3 -c "import secrets; print(secrets.token_urlsafe(32))">
```

Choose one extraction mode:

```bash
# A. Try it immediately without model weights (rule-based baseline):
DEMO_MODE=1

# B. Use the real fine-tuned model:
DEMO_MODE=0
MODEL_PATH=./models/resolvly-complaint-0.5b
```

Start the service:

```bash
mkdir -p data/logs
docker compose up --build -d
```

Verify it is healthy and ready:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/ready
```

Open **http://127.0.0.1:8000/**, enter your API key and extract a complaint.

### Try the API with curl

```bash
curl -s http://127.0.0.1:8000/api/v1/extract \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"narrative":"I was charged an unexpected $350 interest fee by Citi. I contacted the bank and want a refund."}'
```

Example response:

```json
{
  "label": {
    "product_group": "credit_card",
    "issue": "fees_interest",
    "company": "Citi",
    "amount_in_dispute": 350.0,
    "contacted_company_first": true,
    "requested_resolution": "refund"
  },
  "valid": true,
  "notes": [],
  "latency_ms": 925,
  "request_id": "3b0c7e1e-8d2a-4f7e-9a31-2f1b6c4d5e6f"
}
```

> The values above are illustrative; actual quality depends on the selected model and input.

### Load the browser extension (optional)

1. Open `chrome://extensions` (or `edge://extensions`).
2. Enable **Developer mode** → **Load unpacked** → select [`extension/`](extension/README.md).
3. Open the popup, click ⚙, set the service URL (`http://127.0.0.1:8000`) and your API key.

The extension defaults to `localhost` / `127.0.0.1` and requests per-host permission only when you configure a custom HTTPS server.

---

## API reference

Base URL: `http://127.0.0.1:8000` (Compose binds loopback only by default).

### Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/api/v1/extract` (alias `/extract`) | `X-API-Key` when configured | Extract the six fields from a complaint narrative |
| `GET` | `/api/v1/schema` | public | Field vocabulary, limits, auth requirement and model name (no secrets) |
| `GET` | `/health` | public | Liveness; `200` while the process is up |
| `GET` | `/ready` | public | Readiness; `200` only when the model or demo extractor is loaded, else `503` |
| `GET` | `/` | public | Bundled web UI |
| `GET` | `/docs`, `/openapi.json` | public | Only available when `DOCS_ENABLED=1` |

### `POST /api/v1/extract`

Request body (`Content-Type: application/json`, max `MAX_BODY_BYTES`):

```json
{
  "narrative": "I was charged an unexpected $350 interest fee by Citi...",
  "complaint_id": "optional-id",
  "received": "2026-12-30"
}
```

- `narrative` — required, non-blank string, max `MAX_INPUT_CHARS` characters.
- `complaint_id` (≤128 chars) and `received` (≤32 chars) — optional metadata stored in the request log only.
- Unknown fields are rejected (`422`).

Response:

```json
{
  "label": { "...": "six fields or null" },
  "valid": true,
  "notes": [],
  "latency_ms": 120,
  "request_id": "uuid"
}
```

When extraction or validation fails, `label` is `null`, `valid` is `false`, and `notes` explains why. The service never returns a partial label.

### Error format and status codes

Errors return JSON; every response includes `X-Request-ID`.

| Status | Meaning |
|---|---|
| `401` | Missing or invalid API key |
| `405` | Wrong method on `/extract` (`Allow: POST`) |
| `413` | Body exceeds `MAX_BODY_BYTES`, or narrative exceeds `MAX_INPUT_CHARS` |
| `415` | `Content-Type` is not JSON (`application/json` or `+json`), or body is compressed |
| `422` | Request schema error; response is `{"detail": [{"loc","msg","type"}], "request_id": ...}` and never echoes the submitted text |
| `429` | Rate limit exceeded (`Retry-After`) |
| `500` | Unexpected server error; `{"error": "internal server error", "request_id": ...}` |
| `503` | Model unavailable or queue full (`MAX_QUEUE`), or busy past `QUEUE_TIMEOUT_SECONDS` (`Retry-After: 1`) |

---

## Configuration

All settings are read from environment variables (`.env` is loaded by Compose and documented in [`.env.example`](.env.example)).

| Variable | Default | Description |
|---|---|---|
| `API_KEY` | unset | Single client API key. **Required by `compose.yaml`**; leave unset only for local loopback use. |
| `API_KEYS` | unset | Comma-separated keys for zero-downtime rotation; takes precedence over `API_KEY` when set. Compose still requires `API_KEY`. |
| `MODEL_DIR` | unset | Container path to the merged model directory (Compose sets `/models/merged`). Required unless `DEMO_MODE=1`. |
| `MODEL_PATH` | `./models/qwen7b_student_05b_balanced/merged` | Compose-only host path bind-mounted read-only to `/models/merged`. |
| `DEMO_MODE` | `0` | `1` serves the deterministic rule-based extractor (no model; demo only, not the fine-tuned model). |
| `LOCAL_MODE` | `0` | Set by the local installer. Answers only requests addressed to localhost and shows the "Runs on your computer" note. Leave `0` for Docker and hosted use. |
| `INT8` | `0` | Dynamic int8 quantisation for the local model (0 = fp32; int8 broke the 135M pilot). |
| `EAGER_LOAD` | `1` | Load the model during startup so `/ready` is accurate immediately. |
| `MAX_INPUT_CHARS` | `20000` | Maximum narrative length (1–20000). |
| `MAX_BODY_BYTES` | `262144` | Maximum raw request body size (64 B–10 MB). |
| `RATE_LIMIT_PER_MIN` | `60` | Per-client requests per minute (`0` disables; in-memory, per process). |
| `QUEUE_TIMEOUT_SECONDS` | `30` | Max seconds to wait for the single inference worker before `503` (`0` = wait forever). |
| `MAX_QUEUE` | `8` | Requests allowed to wait for the worker (0–32); extra requests get an immediate `503`. |
| `REQUEST_LOG` | `data/logs/requests.jsonl` | JSONL request log path (container default `/data/logs/requests.jsonl`). |
| `LOG_MAX_BYTES` | `50000000` | Rotate the log to `.1` after this size (`0` disables rotation). |
| `CORS_ORIGINS` | empty | Comma-separated explicit origins (e.g. `chrome-extension://<id>,https://app.example.com`). `*` is rejected. Same-origin UI needs none. |
| `DOCS_ENABLED` | `0` | Enable Swagger UI at `/docs` and `/openapi.json`. Keep `0` on the public internet. |
| `TRUST_REQUEST_ID_HEADER` | `0` | Accept a sanitized client/proxy `X-Request-ID` (8–64 chars of `[A-Za-z0-9._:-]`). Enable only behind a trusted proxy. |

Startup fails fast with a clear error if a setting is malformed (for example a blank `API_KEY`, invalid limit, bad CORS origin or missing `MODEL_DIR`).

---

## Architecture

![Customer complaint extraction architecture](docs/architecture.svg)

### Request flow

1. A client (web UI, extension, curl or your app) sends `POST /api/v1/extract` with JSON and `X-API-Key`.
2. The ASGI hardening middleware assigns/propagates `X-Request-ID`, adds security headers, enforces `Content-Type` and the raw body-size cap (including chunked uploads), and applies the CORS policy.
3. The handler checks the API key in constant time, applies the per-client rate limit (failed logins use a separate budget, so they cannot lock out valid keys), and validates the narrative (length, UTF-8, no control characters or lone surrogates, no extra fields).
4. The request waits for the single inference worker (bounded by `MAX_QUEUE` and `QUEUE_TIMEOUT_SECONDS`) and calls the configured extractor:
   - `DEMO_MODE=1` → `serve/demo.py` (`RuleExtractor`, deterministic keyword baseline).
   - `DEMO_MODE=0` → `train/predict.py` loads the merged model from `MODEL_DIR`.
5. Model output is validated by `label/schema.py` and round-tripped through JSON. Invalid or non-finite output becomes `label: null` with notes; notes are bounded UTF-8-safe strings.
6. The service returns the JSON envelope and appends one privacy-safe JSONL record (no narrative) to `REQUEST_LOG`.

The inference worker is intentionally serialized behind one lock (the local model is not thread-safe). Plan for one worker per container; add replicas behind a shared rate limiter if you need more throughput.

### Repository layout

```
serve/        FastAPI service, demo extractor, middleware
label/        label schema, validation, keyword rules, gold-set helpers
train/        LoRA training, prediction/inference, adapter packaging
monitor/      traffic replay and drift monitor
eval/         evaluation harness, baselines, benchmarks, error analysis
web/          bundled CSP-safe web UI (no build step, no CDN)
extension/    Manifest V3 browser extension
data/         data checks/prep scripts, gold set, runtime logs (git-ignored)
resolvly      local launcher (resolvly.cmd on Windows): install, start, update, uninstall
scripts/      local installer, model download, smoke test
tests/        unit, edge-case, production and deployment-config tests
docs/         production review guide and architecture diagram
Dockerfile    CPU-only, non-root, healthchecked image
compose.yaml  hardened local/self-hosted deployment
```

---

## Production deployment

### Docker Compose

```bash
cp .env.example .env
# set API_KEY and MODEL_PATH (or DEMO_MODE=1)
mkdir -p data/logs
docker compose up --build -d
python3 scripts/smoke_test.py --base-url http://127.0.0.1:8000 \
  --api-key "$API_KEY" --wait 60 --expect-docs-disabled
```

What Compose gives you:

- Port published on **`127.0.0.1:8000` only** — put a TLS-terminating reverse proxy in front for remote access, or use Tailscale Funnel (below).
- Container runs as non-root `appuser`.
- `read_only: true` root filesystem, `cap_drop: ALL`, `no-new-privileges`, tmpfs `/tmp`.
- Model directory mounted read-only at `/models/merged`; `data/logs` is the only writable bind mount.
- Refuses to start when `API_KEY` is empty (`${API_KEY:?...}`).
- Healthcheck probes `/ready`, not `/health`, so a broken model marks the container unhealthy.

### Without Compose

```bash
docker build -t complaint-extraction .
docker run -d --name complaint-extraction \
  -p 127.0.0.1:8000:8000 \
  -e MODEL_DIR=/models/merged \
  -e API_KEY="$API_KEY" \
  -e RATE_LIMIT_PER_MIN=60 \
  -v "$(pwd)/models/qwen7b_student_05b_balanced/merged:/models/merged:ro" \
  -v "$(pwd)/data/logs:/data/logs" \
  complaint-extraction
```

The image installs locked dependencies with **CPU-only PyTorch** (`uv pip install --torch-backend cpu`; CUDA/nvidia/triton packages excluded), so it runs on any CPU-only host and is roughly half the size of a CUDA build.

### Public internet checklist

- **TLS:** terminate HTTPS at Caddy or nginx and proxy to `127.0.0.1:8000`; never expose uvicorn directly.
- **API key:** use a long random `API_KEY`; rotate with `API_KEYS=old,new`.
- **Proxy headers:** run uvicorn with `--proxy-headers --forwarded-allow-ips=<proxy-ip>` so rate limiting sees real client IPs; enable `TRUST_REQUEST_ID_HEADER=1` only if the proxy sanitizes/generates `X-Request-ID`.
- **Rate limiting:** the built-in limiter is in-memory and per worker — run one worker or add a shared limiter (e.g. nginx `limit_req`) when scaling.
- **Docs:** keep `DOCS_ENABLED=0`.
- **Logs:** treat `data/logs/requests.jsonl` as sensitive (labels can identify a complaint); restrict access and retention. On Linux ensure `data/logs` is writable by uid `1000` (`chown 1000:1000 data/logs`).
- **CORS:** same-origin UI needs nothing; add explicit origins only for trusted frontends/extensions.

Full deployment, reverse-proxy, key-rotation and security notes: **[docs/PRODUCTION.md](docs/PRODUCTION.md)**.

### Public HTTPS with Tailscale Funnel

A public HTTPS URL without owning a domain or opening router ports. Run this on the
host that runs Docker (a Linux PC or a server is recommended; the container stays
bound to `127.0.0.1:8000` and Tailscale terminates TLS and proxies to it):

```bash
# 1. Install Tailscale and log in (first run prints a browser login link)
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up --hostname=complaint-extraction

# 2. Publish 127.0.0.1:8000 on HTTPS port 443 (first run prints a link to
#    enable Funnel for the tailnet in the Tailscale admin console)
sudo tailscale funnel --bg 8000

# 3. Verify
sudo tailscale funnel status
curl -fsS https://complaint-extraction.<your-tailnet>.ts.net/health
```

- **URL:** `https://<hostname>.<tailnet>.ts.net/` serves the web UI at `/`; API clients
  still send `X-API-Key`. The TLS certificate is issued automatically a few seconds
  after Funnel is enabled, and the hostname appears in public DNS only after that.
  Local resolvers that cached the earlier NXDOMAIN may need a few minutes or a DNS
  cache flush (`sudo dscacheutil -flushcache; sudo killall -HUP mDNSResponder` on macOS).
- **Persistence:** on Linux, tailscaled is a system service and the `--bg` Funnel
  config persists across reboots; Compose's `restart: unless-stopped` brings the
  container back once Docker starts. On a laptop (e.g. macOS) the URL is reachable
  only while the machine is awake, logged in and Docker is running — use an
  always-on Linux host for 24/7 public access.
- **macOS rootless note:** the Homebrew `tailscale` formula normally needs root
  (`sudo brew services start tailscale`). Without sudo, run
  `tailscaled --tun=userspace-networking --statedir=~/.tailscale-funnel/state --socket=~/.tailscale-funnel/tailscaled.sock`,
  then pass the same `--socket` to `tailscale up --hostname=complaint-extraction --accept-dns=false`
  and `tailscale funnel --bg 8000`.
- **Rate limiting:** all Funnel traffic reaches uvicorn from the local Funnel proxy,
  so the default per-IP limiter (`RATE_LIMIT_PER_MIN=60`) is effectively one shared
  bucket. Raise it or front the service with a proxy that forwards client IPs if
  multiple clients will use it heavily. Leave `TRUST_REQUEST_ID_HEADER=0`.
- **Smoke test:** `scripts/smoke_test.py --base-url https://<hostname>.<tailnet>.ts.net --api-key ...`
  passes health, readiness, auth, UI and schema checks. The oversized-body check can
  raise `BrokenPipeError` because the Funnel edge closes an upload over
  `MAX_BODY_BYTES` before the app's 413 is delivered; the localhost smoke test covers
  that path.
- **Disable:** `sudo tailscale funnel --https=443 off` (or `sudo tailscale funnel reset`)
  and `docker compose down`.

---

## Operations

### Health and endpoints

```bash
curl -fsS http://127.0.0.1:8000/health   # liveness
curl -fsS http://127.0.0.1:8000/ready    # readiness (200 or 503)
```

### Smoke test

Stdlib-only end-to-end check (45 assertions with `--expect-docs-disabled`) covering security headers, auth, validation, error codes, UI assets and extraction:

```bash
python3 scripts/smoke_test.py --base-url https://complaints.example.com \
  --api-key "$API_KEY" --wait 30 --expect-docs-disabled
```

### Logs and monitoring

```bash
docker compose logs -f
docker compose ps
tail -f data/logs/requests.jsonl
```

Each request log entry includes request ID, timestamp, optional `complaint_id`/`received`, word count, queue/latency timings, attempts, validity, label, notes and model name. Logs rotate at `LOG_MAX_BYTES`.

Drift monitoring (run after collecting live traffic):

```bash
uv run --group ml python monitor/drift.py --log data/logs/requests.jsonl \
  --ref-accuracy 0.605 --json-out reports/drift_summary.json
```

Replay benchmark (`monitor/replay.py`) and drift results are described in [reports/drift.md](reports/drift.md).

### Model updates

Replace the directory pointed to by `MODEL_PATH`, restart the stack, wait for `/ready == 200`, then run the smoke test and monitor drift.

### Troubleshooting

| Symptom | Check |
|---|---|
| Container unhealthy / `/ready` returns `503` | `docker compose logs`; verify `MODEL_PATH` exists and contains a valid merged model, or set `DEMO_MODE=1` for a trial. |
| `API_KEY` missing error on `docker compose up` | Set a non-empty `API_KEY` in `.env`. |
| `/extract` returns `401` | Send the key as `X-API-Key` matching `.env`. |
| `/extract` returns `429` | Raise `RATE_LIMIT_PER_MIN` or add proxy-level limiter; wait for the window to reset. |
| `data/logs` write errors | Ensure the host directory is writable by container uid `1000` (`chown 1000:1000 data/logs` on Linux). |
| Slow first request | `EAGER_LOAD=1` loads the model at startup; watch `/ready` until `200`. |

---

## Model quality and research

The project also includes the full research pipeline that produced the local model: CFPB data preparation, teacher labelling, LoRA fine-tuning, evaluation, packaging and drift analysis. Full decisions and caveats are in [NOTES.md](NOTES.md) and [MODEL_CARD.md](MODEL_CARD.md).

All numbers below are on the 200-row gold set (val, Jul–Dec 2025):

| Model | Valid JSON | Product | Issue | Company | Amount has / none | Contacted | Resolution |
|---|---|---|---|---|---|---|---|
| keyword rules | 100% | 52.0% | 34.0% | 53.0% | 77.6% / 88.7% | 58.0% | **61.5%** |
| Qwen2.5-0.5B, prompted, no tuning | 100% | 19.4%* | 23.0% | 71.5% | 72.4% / 42.3% | 64.0% | 12.5% |
| Qwen2.5-1.5B, prompted, no tuning | 83.5% | 40.7% | 26.9% | 79.0% | 77.6% / 86.4% | 73.7% | 38.9% |
| **student: SmolLM2-135M + LoRA (CPU pilot, 1,600 v1 ex.)** | 99.0% | 51.5% | 27.3% | 79.3% | 81.0% / 90.7% | 75.3% | 26.3% |
| student: Qwen2.5-0.5B + LoRA (MPS, 500 7B v2 ex.) | 99.5% | 48.2% | 36.7% | 68.8% | 75.9% / 92.2% | 74.4% | 37.2% |
| **student: Qwen2.5-0.5B + LoRA (MPS, 1,250 balanced 7B v2 ex. + rule-distilled resolution)** | **100%** | 60.5% | 53.0% | 79.0% | 77.6% / 95.8% | 76.0% | 60.0% |
| teacher: Qwen2.5-3B-Instruct (prompt v2, MPS) | 78.0% | — | 41.0% | 79.5% | 75.6% / **97.3%** | 59.0% | 36.5% |
| teacher: qwen2.5-coder:7b (prompt v2, Ollama) | **100%** | — | **61.0%** | 85.5% | 81.0% / 93.7% | **88.0%** | 44.5% |
| teacher: Qwen2.5-7B-Instruct 4-bit, focused resolution prompt (MLX) | — | — | — | — | — | — | 63.5% |
| teacher: Qwen2.5-14B-AWQ (prompt v1, Kaggle) | 100% | **60.0%** | 50.5% | **88.5%** | **84.5%** / 94.4% | 86.5% | 46.5% |

\* on all 5,000 val rows.

The deployed student was retrained on 1,250 teacher-labelled train examples (the original
md5-ordered 500 plus 750 new rows, 75 per product group, to remove the skewed training sample).
`requested_resolution` targets in those 1,250 rows were relabelled with the deterministic
explicit-request rules (`eval/rules.py`), because the 7B teacher systematically over-predicted
non-null resolutions (9% null vs 42% in gold). Macro-F1: issue 0.404 (was 0.237),
requested_resolution 0.349 (was 0.323; the rule-distilled labels match gold nulls but rarely
use the rare `other`/`correction` classes).

**Serving benchmarks**
- Apple Silicon arm64 MPS (`Qwen2.5-0.5B-Instruct` balanced merged, `eval/benchmark.py --rows 20`): cold load **5.42 s**, p50 **1,236.5 ms**, p95 **1,774.9 ms**, throughput **0.814 req/s**, peak RSS **627.6 MB**.
- Docker Desktop CPU container on the same Mac (real model mounted read-only): `/ready` healthy, 44 local smoke checks passed, one sample extraction took **~20 s** (fp32 CPU, single worker). Measure on your deployment host before sizing.
- 2-core 2017 laptop CPU (135M fp32 pilot, batch 1): 513 MB model, ~6 s per complaint, 1.8 CPU-hours per 1,000 complaints. Dynamic int8 broke the 135M pilot (0/30 valid), so it serves fp32.

**Data splits:** CFPB Consumer Complaint Database (16.6M complaints, 3.8M with narratives, 2015–Jun 2026), cleaned and near-deduplicated, split by date: train 2015–Jun 2025 (20k sampled), val Jul–Dec 2025 (5k), replay Jan–Jun 2026 (10k natural mix). Personal details are redacted by the CFPB.

**Important limitations**
- **Model quality is the biggest risk.** On the gold set the current student reaches 53.0% on `issue` and 60.0% on `requested_resolution` (macro-F1 0.404 / 0.349); treat outputs as assistive suggestions that need review, not decisions. The gold set is model-labelled (199/200 by Claude), not human ground truth, and scores are same-period. The resolution labels come from deterministic rules, so rare resolution classes (`other`, `correction`, `stop_contact`) have low recall.
- **`DEMO_MODE=1` is the keyword baseline**, not the fine-tuned model — never use it for real extraction.
- **No multi-tenancy** — authentication is a shared API key; the rate limit is per client IP.
- **TLS and proxy** — not built in; always use a reverse proxy for remote access.
- **Extension** — load-unpacked only; the API key is stored in `chrome.storage.local`.

---

## Local development

Requirements: Python 3.11, [uv](https://docs.astral.sh/uv/). On Windows set `PYTHONUTF8=1`.

```bash
uv sync --group dev --group ml      # dev + ML/runtime dependencies
uv run pytest                       # 154 tests, no model or download needed
uvx ruff check label train serve monitor eval tests scripts
```

Run locally:

```bash
# Rule-based demo mode (no model needed)
make run-demo                       # http://127.0.0.1:8000/

# Real model
MODEL_DIR=models/qwen7b_student_05b_balanced/merged make run
```

Make targets:

| Target | Purpose |
|---|---|
| `make test` | Run pytest |
| `make lint` | Run ruff |
| `make run` / `make run-demo` | Run uvicorn with real model / demo extractor |
| `make smoke API_KEY=...` | Smoke test a locally running server |
| `make docker-config` | Validate compose config |
| `make docker-build` / `docker-up` / `docker-down` | Docker workflow |

### Research pipeline

```bash
uv run python data/check_data.py          # phase 1: ~1 GB CFPB download, once
uv run python data/prep.py                # phase 2: clean, dedupe, split, sample
# phase 3: run notebooks/label_kaggle.ipynb on Kaggle (GPU), copy labels to data/labels/
uv run python eval/rules.py --split val
uv run python eval/evaluate.py data/labels/val.jsonl

# phases 5-7: LoRA fine-tune, evaluate, package merged model
# Deployed student: 1,250 teacher labels (500 original + 750 balanced, 75 per product group),
# with requested_resolution distilled from eval/rules.py (strict explicit-request reading).
uv run --group ml python train/train_lora.py --model Qwen/Qwen2.5-0.5B-Instruct \
    --labels data/labels/train_qwen7b_combined_rulesres.jsonl --split train \
    --epochs 1 --lr 2e-4 --rank 16 --grad-accum 8 --max-len 768 \
    --out models/qwen7b_student_05b_balanced_rulesres
uv run --group ml python train/predict.py --adapter models/qwen7b_student_05b_balanced_rulesres/merged \
    --split val --gold-only --out data/predictions/student_qwen7b_05b_balanced_merged_val_gold.jsonl
uv run python eval/evaluate.py data/predictions/student_qwen7b_05b_balanced_merged_val_gold.jsonl \
    --split val --json-out reports/eval_qwen7b_05b_balanced.json

# CPU pilot (kept for reference)
uv run --group ml python train/train_lora.py --model HuggingFaceTB/SmolLM2-135M-Instruct \
    --labels data/labels/val_v1.jsonl --n-train 1600 --lr 3e-4 --max-len 768 --out models/pilot
uv run --group ml python train/predict.py --adapter models/pilot/adapter --gold-only
uv run python label/gold.py score data/predictions/student_pilot_val_gold.jsonl
uv run --group ml python train/package.py --adapter models/pilot/adapter

# phases 8-9: serve, replay and monitor drift
MODEL_DIR=models/pilot/merged uv run --group ml uvicorn serve.app:app --port 8000
MODEL_DIR=models/pilot/merged uv run --group ml python monitor/replay.py --per-month 100
uv run --group ml python monitor/drift.py --ref-accuracy 0.515
```

### Benchmarking

```bash
uv run --group ml python eval/benchmark.py --model models/qwen7b_student_05b_balanced/merged --rows 20 --out reports/benchmark.json
uv run python eval/evaluate.py data/predictions/student_qwen7b_05b_val_gold.jsonl --json-out reports/eval.json
uv run --group ml python monitor/drift.py --log data/logs/requests_qwen7b_05b.jsonl --ref-accuracy 0.605 --json-out reports/drift_summary.json
```

---

## Testing and CI

- **154 tests** covering serving, the local installer, production hardening, adversarial edge cases and deployment-config wiring (`tests/`).
- **CI** (`.github/workflows/ci.yml`) on push/PR to `main`:
  1. `lint-and-test`: install locked deps, `ruff`, validate extension manifest and web assets, run `pytest -v`.
  2. `local-install`: run the installer in demo mode on macOS, Linux and Windows.
  3. `docker`: validate `compose.yaml`, build the image, run `scripts/smoke_test.py` against the container with auth and docs disabled.

## Documentation

- [docs/PRODUCTION.md](docs/PRODUCTION.md) — production readiness review, security recipe, deployment and verification record.
- [extension/README.md](extension/README.md) — browser extension installation and permissions.
- [MODEL_CARD.md](MODEL_CARD.md) — model details and evaluation caveats.
- [NOTES.md](NOTES.md) — design decisions, pipeline phases and research notes.
- [reports/drift.md](reports/drift.md) — drift analysis on 2026 replay traffic.

## Licence

Copyright 2026-2027 bhzcode1. The code is released under the [Apache License 2.0](LICENSE).

The model is under the same licence. It is a fine-tuned version of
[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Copyright 2024 Alibaba Cloud
(see [docs/model/LICENSE](docs/model/LICENSE)). The complaint data comes from the public CFPB Consumer
Complaint Database.
