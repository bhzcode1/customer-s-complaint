# Complaint extraction with a small fine-tuned LLM

Reads a US consumer financial complaint written in free text and returns its key facts as JSON:

```json
{"product_group": "credit_card", "issue": "fees_interest", "company": "Citi",
 "amount_in_dispute": 35.0, "contacted_company_first": true, "requested_resolution": "refund"}
```

The question behind the project: can a small model, trained on labels from a large one, get
close enough at a fraction of the cost, run on an ordinary laptop, and be monitored once the
complaints it sees start to look different?

**Status:** the full pipeline runs end to end, from raw data to a served model with drift
monitoring. The repository contains multiple model experiments; see [Results](#results) and [Limits](#limits) for the exact model, dataset and evaluation caveats.

## Architecture

The diagram separates the **offline training pipeline** from the **online inference service** and its monitoring loop.

![Customer Complaint Extraction architecture](docs/architecture.svg)

### How an extraction request works

1. A client submits a complaint narrative to `POST /extract`.
2. FastAPI validates the input and applies the configured API-key and rate-limit controls.
3. The configured merged student model generates the six complaint fields.
4. The output is checked against the shared label schema. If generation fails or validation fails, the API returns a safe null result rather than a partial label.
5. The service returns structured JSON and appends request metadata to a JSONL log for later monitoring.

### Example API request

```bash
curl -X POST http://localhost:8000/extract \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: your-secret-key" \\
  -d '{
    "narrative": "I was charged an unexpected $350 interest fee by Citi. I contacted the bank and want a refund."
  }'
```

### Example response

The following is an **illustrative example**, not a live model prediction. Actual extraction quality depends on the selected model and input.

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
  "request_id": "example-request-id"
}
```

The response envelope includes schema validity, validation notes, measured request latency and a request ID for tracing. The latency above is only an example; use the benchmark commands below for measurements on your hardware.

## Use it

Three ways in, all backed by the same validated API:

| Way | How | Best for |
|---|---|---|
| **Web UI** | `make run-demo` (rule-based demo extractor, no model needed) or `MODEL_DIR=... make run`, then open <http://127.0.0.1:8000/> | Trying it, manual review, internal tools |
| **Browser extension** (Chrome / Edge, Manifest V3) | Load `extension/` unpacked; see [extension/README.md](extension/README.md) | Extracting while reading a complaint in the browser |
| **API** | `POST /api/v1/extract` (alias `/extract`), `GET /api/v1/schema` | Integrating with your own tools |

The web UI is served by FastAPI itself (`web/`), needs no build step or CDN, and stores an
API key only in the tab's `sessionStorage`. The extension keeps settings in
`chrome.storage.local` and asks for per-host permission only when you configure a custom
server URL.

For production: see [docs/PRODUCTION.md](docs/PRODUCTION.md) for the readiness review,
security controls (CSP, CORS allow-list, body-size cap, API-key rotation, eager model load,
log rotation), the Docker Compose setup, reverse-proxy notes and residual risks.
`.env.example` documents every setting.

## Data

[CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
(Hugging Face mirror): 16.6M complaints, 3.8M with a written narrative, 2015 to June 2026.
Personal details are redacted by the CFPB (`XXXX`; from 2024 even years: `XX/XX/year>`).

After cleaning and de-duplication (exact + MinHash near-duplicates, earliest copy kept), the data
is split **by date**, so evaluation looks like deployment:

| Split | Period | Rows | Sampling |
|---|---|---|---|
| train | 2015 to Jun 2025 | 20,000 | 2,000 per product group |
| val | Jul to Dec 2025 | 5,000 | 500 per product group |
| replay | Jan to Jun 2026 | 10,000 | natural mix (stands in for live traffic) |

## Pipeline

| Phase | What | Code |
|---|---|---|
| 1 | Download narratives, data-quality gate | `data/check_data.py` |
| 2 | Clean, dedupe, date split, sample | `data/prep.py` |
| 3 | Label schema; teacher labels (Qwen2.5-14B on a free Kaggle GPU); 200-row gold set | `label/`, `notebooks/label_kaggle.ipynb` |
| 5 (full) | Student on the 20k train labels, free Kaggle GPU | `notebooks/train_kaggle.ipynb` |
| 4 | Evaluation harness; baselines (rules, prompted small models, teacher) | `eval/` |
| 5 | LoRA fine-tuning of the student | `train/train_lora.py` |
| 6 | Error analysis | `eval/errors.py` |
| 7 | Merge + int8 quantisation, latency and cost | `train/package.py` |
| 8 | HTTP service with request log | `serve/app.py` |
| 9 | Replay 2026 traffic through the service, drift report | `monitor/` |

Design notes, every decision and its reason, and an interview question per phase are in
[NOTES.md](NOTES.md).

### Label schema

| Field | Values |
|---|---|
| `product_group` | 10 groups; the CFPB's own filed product (known for every complaint) |
| `issue` | 13 categories with a precedence order (`label/schema.py`) |
| `company` | name as written, or null if redacted |
| `amount_in_dispute` | number or null (no amount in ~65% of recent complaints) |
| `contacted_company_first` | true / false / null |
| `requested_resolution` | refund, deletion, correction, stop_contact, other, or null (explicit asks only) |

## Results

All numbers on the 200-row gold set (val, Jul-Dec 2025; product scored against the CFPB's own
product). Full tables, decisions and caveats: [NOTES.md](NOTES.md), [MODEL_CARD.md](MODEL_CARD.md).

| Model | Valid JSON | Product | Issue | Company | Amount has / none | Contacted | Resolution |
|---|---|---|---|---|---|---|---|
| keyword rules | 100% | 52.0% | 34.0% | 53.0% | 77.6% / 88.7% | 58.0% | **61.5%** |
| Qwen2.5-0.5B, prompted, no tuning | 100% | 19.4%* | 23.0% | 71.5% | 72.4% / 42.3% | 64.0% | 12.5% |
| Qwen2.5-1.5B, prompted, no tuning | 83.5% | 40.7% | 26.9% | 79.0% | 77.6% / 86.4% | 73.7% | 38.9% |
| **student: SmolLM2-135M + LoRA (CPU pilot, 1,600 v1 ex.)** | 99.0% | 51.5% | 27.3% | 79.3% | 81.0% / 90.7% | 75.3% | 26.3% |
| **student: Qwen2.5-0.5B + LoRA (MPS, 500 7B v2 ex.)** | **99.5%** | 48.2% | 36.7% | 68.8% | 75.9% / 92.2% | 74.4% | 37.2% |
| teacher: Qwen2.5-3B-Instruct (prompt v2, MPS) | 78.0% | — | 41.0% | 79.5% | 75.6% / **97.3%** | 59.0% | 36.5% |
| teacher: qwen2.5-coder:7b (prompt v2, Ollama) | **100%** | — | **61.0%** | 85.5% | 81.0% / 93.7% | **88.0%** | 44.5% |
| teacher: Qwen2.5-14B-AWQ (prompt v1, Kaggle) | 100% | **60.0%** | 50.5% | **88.5%** | **84.5%** / 94.4% | 86.5% | 46.5% |

\* on all 5,000 val rows.

**What the pilot shows**
- Fine-tuning a 135M model on 1,600 teacher labels (160 min on a laptop CPU) gives valid JSON 99%
  of the time and gets close to the 14B teacher on the fields copied from the text (company,
  amount, contacted). Prompting larger untuned models (0.5B, 1.5B) does worse.
- On the category fields (issue, resolution) it is weak. Error analysis traces most of the
  resolution gap to the labels, not the model: it agrees 57% with its teacher but 26% with the gold
  set, because the teacher labels used the first (v1) definitions. Prompt v2 fixes the definitions;
  relabelling needs the GPU run.
- The gold set itself shows the teacher's ceiling on these fields is set by definition clarity:
  52% on issue and resolution under the first definitions.

**Serving and cost**
- 2-core 2017 laptop CPU (135M fp32 pilot, batch size 1): 513 MB model, ~6 s per complaint, 1.8 CPU-hours per 1,000 complaints. PyTorch dynamic int8 broke the model (0/30 valid), so it serves fp32.
- Apple Silicon arm64 MPS (`Qwen2.5-0.5B-Instruct` merged, `eval/benchmark.py --rows 20`): **cold load `3.01 s`**, **p50 `912.2 ms`**, **p95 `1,190.9 ms`**, **mean `925.1 ms`**, **throughput `1.081 req/s`**, **peak RSS `624.5 MB`**.
- FastAPI hardening (`serve/app.py`): non-blank + max-length input validation (`422`/`413`), optional constant-time `X-API-Key` auth (`API_KEY`), per-client sliding-window rate limiting (`RATE_LIMIT_PER_MIN=60`, `429`), schema re-validation guard (never returns partial JSON), thread-safe JSONL logging, `/health` & `/ready` endpoints, and safe error responses with `X-Request-ID`.

## Production Deployment (Docker)

```bash
cp .env.example .env          # set API_KEY (required) and MODEL_PATH (or DEMO_MODE=1 to try it)
mkdir -p data/logs
docker compose up --build -d  # binds 127.0.0.1:8000 only; put a TLS proxy in front for remote access
make smoke API_KEY="$API_KEY" # end-to-end HTTP smoke test (scripts/smoke_test.py)
```

Or without Compose:

```bash
docker build -t complaint-extraction .
docker run -p 127.0.0.1:8000:8000 \
  -e MODEL_DIR=/models/merged \
  -e API_KEY="$API_KEY" \
  -e RATE_LIMIT_PER_MIN=60 \
  -v "$(pwd)/models/qwen7b_student_05b/merged:/models/merged:ro" \
  -v "$(pwd)/data/logs:/data/logs" \
  complaint-extraction
```

The container runs as non-root, its healthcheck probes `/ready` (not `/health`), and
`compose.yaml` adds a read-only root filesystem, drops all capabilities, sets
`no-new-privileges`, maps `MODEL_PATH` onto `/models/merged` read-only, passes `DEMO_MODE`
through and refuses to start without a non-empty `API_KEY`. The image installs the locked
dependencies with CPU-only PyTorch (`uv pip install --torch-backend cpu`, CUDA wheels
excluded), which keeps it ~2.2 GB instead of ~4 GB and runs on any CPU-only host. See
[docs/PRODUCTION.md](docs/PRODUCTION.md) for the reverse-proxy, CORS and key-rotation recipe.

CI/CD (`.github/workflows/ci.yml`) runs `ruff check`, validates the extension manifest and
web assets, runs `pytest -v`, then validates `compose.yaml`, builds the Docker image and runs
`scripts/smoke_test.py` against the container (auth enabled, docs disabled).

## Benchmarking & Reproducible Metrics

```bash
uv run --group ml python eval/benchmark.py --model models/qwen7b_student_05b/merged --rows 20 --out reports/benchmark.json
uv run python eval/evaluate.py data/predictions/student_qwen7b_05b_val_gold.jsonl --json-out reports/eval.json
uv run --group ml python monitor/drift.py --log data/logs/requests_qwen7b_05b.jsonl --ref-accuracy 0.482 --json-out reports/drift_summary.json
```

**Drift** (600 complaints from Jan-Jun 2026 replayed through the service): the monitor raises a
retrain alert every month. Credit reporting falls from 75% of complaints to 0-2% (product-mix PSI
3.7-7.9 on the true product, 1.7-2.4 on the model's answers, threshold 0.25) and the median
complaint grows from 108 to 164-223 words. Valid output stays at 98-100%.
See [reports/drift.md](reports/drift.md).

![drift](reports/drift.png)

## How to run

Needs Python 3.11 and [uv](https://docs.astral.sh/uv/). On Windows set `PYTHONUTF8=1`.

```bash
uv sync                                   # core: data, labels, evaluation
uv sync --group ml                        # + training, serving, monitoring (PyTorch CPU)
uv run pytest                             # all tests, no download needed

uv run python data/check_data.py          # phase 1: ~1 GB download, once
uv run python data/prep.py                # phase 2: ~3 min
# phase 3: run notebooks/label_kaggle.ipynb on Kaggle (GPU T4 x2), copy labels to data/labels/
uv run python eval/rules.py --split val   # phase 4
uv run python eval/evaluate.py data/labels/val.jsonl

# phase 5-7 (CPU pilot; on a GPU use a larger --model and the full train labels)
uv run --group ml python train/train_lora.py --model HuggingFaceTB/SmolLM2-135M-Instruct \
    --labels data/labels/val_v1.jsonl --n-train 1600 --lr 3e-4 --max-len 768 --out models/pilot
uv run --group ml python train/predict.py --adapter models/pilot/adapter --gold-only
uv run python label/gold.py score data/predictions/student_pilot_val_gold.jsonl
uv run --group ml python train/package.py --adapter models/pilot/adapter

# phase 8-9
MODEL_DIR=models/pilot/merged uv run --group ml uvicorn serve.app:app --port 8000
MODEL_DIR=models/pilot/merged uv run --group ml python monitor/replay.py --per-month 100
uv run --group ml python monitor/drift.py --ref-accuracy 0.515

# no model at hand? try the web UI with the rule-based demo extractor:
make run-demo                 # -> http://127.0.0.1:8000/
```

## Limits

- **Pilot scale.** No GPU was available, so the student is 135M parameters trained on 1,600
  val rows with teacher labels. The planned run (teacher labels for the 20k train rows with prompt
  v2, a 0.5-1.5B student) is ready in `notebooks/label_kaggle.ipynb` and `train/train_lora.py`.
- **Same-period evaluation.** The pilot trains and tests on Jul-Dec 2025 complaints (different
  complaints, de-duplicated), so gold scores lack the time gap the design calls for; the 2026
  replay covers it.
- **Gold set by a model.** 199 of 200 gold rows were labelled blind by Claude from the text, using
  the written definitions; it is a second-model reference, not human ground truth.
- **Label definitions.** The teacher labels for val use prompt v1; the gold set uses v2.
- **Redacted data.** Names, dates and, since 2024, years are removed by the CFPB, which caps what
  any model can extract.
- **Sampling.** The replay uses 100 complaints per month (600 of 10,000) to fit CPU time (40/month, 240 total, on the local MPS replay).
- **Docker runtime check.** The image was built and `docker compose up` was smoke-tested locally on Docker Desktop (arm64) with `DEMO_MODE=1`, non-root user, read-only root filesystem and dropped capabilities: 45/45 checks passed and the healthcheck reached `healthy`. The real fine-tuned model was not loaded in the container because the weights are not in the repository; test that path on the deployment host. CI builds the image on amd64 and runs the same smoke test.
