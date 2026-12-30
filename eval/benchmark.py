"""Benchmark inference latency (cold load, p50, p95), throughput, and RSS memory.

Measures real performance on the current host (CPU, CUDA, or Apple Silicon MPS).
Run:
  uv run --group ml python eval/benchmark.py --model models/qwen7b_student_05b_balanced/merged --rows 20
"""

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "label"))
from gold import GOLD, read_jsonl  # noqa: E402
from predict import Student  # noqa: E402


def rss_mb() -> float:
    """Peak RSS in MB (macOS reports bytes; Linux reports KB)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return round(usage / divisor, 1)


def percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, int(q * len(s)))
    return s[idx]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", type=Path, required=True, help="merged model or adapter directory")
    p.add_argument("--rows", type=int, default=20, help="number of gold rows to benchmark")
    p.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    a = p.parse_args()

    ids = {r["complaint_id"] for r in read_jsonl(GOLD)}
    val_path = (ROOT / "data" / "processed" / "val.parquet").as_posix()
    rows = [
        text
        for cid, text in duckdb.sql(
            f"SELECT complaint_id, narrative FROM '{val_path}' ORDER BY md5(complaint_id)"
        ).fetchall()
        if cid in ids
    ][: a.rows]
    if not rows:
        raise SystemExit("No benchmark rows found")

    t_load = time.monotonic()
    student = Student(a.model)
    cold_load_s = round(time.monotonic() - t_load, 2)

    # Warm-up (excluded from latency stats).
    student.extract(rows[0])

    latencies_ms = []
    valid = 0
    t_start = time.monotonic()
    for text in rows:
        t0 = time.monotonic()
        label, _, _, _ = student.extract(text)
        latencies_ms.append((time.monotonic() - t0) * 1000)
        if label is not None:
            valid += 1
    total_s = time.monotonic() - t_start

    result = {
        "model": str(a.model),
        "device": student.device,
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "pid": os.getpid(),
        "rows": len(rows),
        "valid_rate": round(valid / len(rows), 4),
        "cold_load_s": cold_load_s,
        "latency_ms_mean": round(sum(latencies_ms) / len(latencies_ms), 1),
        "latency_ms_p50": round(percentile(latencies_ms, 0.50), 1),
        "latency_ms_p95": round(percentile(latencies_ms, 0.95), 1),
        "throughput_req_per_s": round(len(rows) / total_s, 3),
        "peak_rss_mb": rss_mb(),
    }
    print(json.dumps(result, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
