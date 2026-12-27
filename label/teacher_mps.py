"""Local Apple Silicon (MPS) teacher labeller using Transformers.

Reuses the exact prompt v2 (SYSTEM), truncation, and parse()/validate() from
label/teacher.py so outputs match the OpenAI-compatible teacher format and are
scored identically by eval/evaluate.py and label/gold.py.

Append-only JSONL: safe to interrupt and resume.

Run:
  uv run --group ml python label/teacher_mps.py --split val --gold-only \
      --model Qwen/Qwen2.5-3B-Instruct --out data/labels/val_local_gold.jsonl
  uv run --group ml python label/teacher_mps.py --split train --limit 2000 \
      --model Qwen/Qwen2.5-3B-Instruct --out data/labels/train_local.jsonl
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from gold import GOLD, read_jsonl  # noqa: E402
from teacher import LABELS, PROCESSED, PROMPT_VERSION, SYSTEM, parse, truncate  # noqa: E402

MAX_NEW_TOKENS = 220


def load_model(model_name, dtype=torch.float16):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"loading {model_name} on {device} ({dtype})", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    return tok, model, device


@torch.inference_mode()
def generate_one(tok, model, device, narrative):
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": truncate(narrative)},
    ]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    out = model.generate(
        **ids,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--split", default="val", choices=["train", "val", "replay"])
    p.add_argument("--gold-only", action="store_true", help="only the 200 gold rows")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    a = p.parse_args()

    out = a.out or LABELS / f"{a.split}_local{'_gold' if a.gold_only else ''}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    parquet = (PROCESSED / f"{a.split}.parquet").as_posix()
    rows = duckdb.sql(
        f"SELECT complaint_id, narrative FROM '{parquet}' ORDER BY md5(complaint_id)"
    ).fetchall()
    if a.gold_only:
        ids = {r["complaint_id"] for r in read_jsonl(GOLD)}
        rows = [r for r in rows if r[0] in ids]
    if a.limit:
        rows = rows[:a.limit]

    done = set()
    if out.exists():
        for r in read_jsonl(out):
            if r.get("model") == a.model and r.get("prompt_version") == PROMPT_VERSION:
                done.add(r["complaint_id"])
    todo = [r for r in rows if r[0] not in done]
    print(f"{len(rows):,} target rows ({len(done):,} already done, {len(todo):,} to label) -> {out}", flush=True)
    if not todo:
        return

    dtype = getattr(torch, a.dtype)
    tok, model, device = load_model(a.model, dtype=dtype)

    times = []
    valid = 0
    with open(out, "a", encoding="utf-8") as f:
        for i, (cid, text) in enumerate(todo, 1):
            t0 = time.time()
            raw = generate_one(tok, model, device, text)
            label, errors = parse(raw)
            dt = time.time() - t0
            times.append(dt)
            if label is not None:
                valid += 1
            rec = {
                "complaint_id": cid,
                "label": label,
                "errors": errors,
                "raw": raw,
                "model": a.model,
                "prompt_version": PROMPT_VERSION,
                "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seconds": round(dt, 2),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(todo):
                mean_s = sum(times) / len(times)
                eta_min = mean_s * (len(todo) - i) / 60
                print(
                    f"  {i}/{len(todo)}  valid {valid}/{i} ({100*valid/i:.1f}%)  "
                    f"{mean_s:.2f} s/row  ETA {eta_min:.1f} min",
                    flush=True,
                )


if __name__ == "__main__":
    main()
