"""Phase 5: LoRA fine-tuning of a small instruct model on teacher labels (CPU, MPS or CUDA).

Loss is computed on the assistant's JSON only (the instruction and complaint are context, not
something to learn to write). Seed, data, and all settings are saved next to the adapter so a
run can be repeated.

By default MPS/CUDA runs use bfloat16 (about 2x faster than fp32 on Apple Silicon) and no
gradient checkpointing, which fits a 0.5B-1.5B student comfortably. `--balance` re-samples the
training rows to equal counts per label class, which matters when the teacher labels came from a
skewed slice of the data (see NOTES.md, phase 5 note on balanced training).

Run (pilot on this laptop's CPU):
  uv run --group ml python train/train_lora.py --model HuggingFaceTB/SmolLM2-360M-Instruct \
      --labels data/labels/val_v1.jsonl --split val --n-train 1500 --out models/pilot

Run (Qwen2.5-0.5B student on balanced teacher labels, Apple Silicon):
  uv run --group ml python train/train_lora.py --model Qwen/Qwen2.5-0.5B-Instruct \
      --labels data/labels/train_qwen7b_balanced.jsonl --split train \
      --balance product_group --out models/qwen7b_student_05b_balanced
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from sft_data import build, gold_ids  # noqa: E402

ROOT = Path(__file__).parent.parent


def encode(tok, msgs, max_len):
    """input_ids and labels; labels are -100 (ignored) everywhere except the assistant reply.
    If the example is longer than max_len tokens, the complaint is shortened (never the target):
    cutting the end of the token sequence instead would drop the JSON, leave no token to learn
    from, and give a NaN loss (seen in the first benchmark)."""
    words = msgs[1]["content"].split()
    while True:
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"]
        if len(f_ids) <= max_len or len(words) < 20:
            break
        words = words[:int(len(words) * 0.85)]
        msgs = [msgs[0], {**msgs[1], "content": " ".join(words) + " ..."}, msgs[2]]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return torch.tensor(f_ids), torch.tensor(labels)


def balance_data(data, fields, seed):
    """Re-sample rows to the same count per class (tuple of `fields`), with replacement.

    A natural (skewed) training sample makes the student reproduce that prior even when the
    evaluation or production mix differs. Equalising class counts removes that bias.
    """
    buckets = defaultdict(list)
    for row in data:
        label = json.loads(row[1][2]["content"])
        key = tuple(label.get(f) for f in fields)
        buckets[key].append(row)
    target = max(len(rows) for rows in buckets.values())
    rng = random.Random(seed)
    out = []
    for key in sorted(buckets, key=lambda k: tuple("" if v is None else str(v) for v in k)):
        rows = buckets[key]
        out.extend(rows[rng.randrange(len(rows))] for _ in range(target))
    rng.shuffle(out)
    return out, {str(k): target for k in buckets}


def collate(batch, pad_id):
    """Pad a micro-batch to its longest sequence; ignored label positions stay -100."""
    width = max(len(ids) for ids, _ in batch)
    ids_out, labels_out, masks = [], [], []
    for ids, labels in batch:
        pad = width - len(ids)
        ids_out.append(torch.cat([ids, torch.full((pad,), pad_id, dtype=ids.dtype)]))
        labels_out.append(torch.cat([labels, torch.full((pad,), -100, dtype=labels.dtype)]))
        masks.append(torch.cat([torch.ones(len(ids), dtype=torch.long), torch.zeros(pad, dtype=torch.long)]))
    return torch.stack(ids_out), torch.stack(labels_out), torch.stack(masks)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--labels", type=Path, required=True, help="teacher labels JSONL")
    p.add_argument("--split", default="val", help="split the labels belong to")
    p.add_argument("--n-train", type=int, default=None, help="use the first N examples (md5 order)")
    p.add_argument("--balance", nargs="*", default=[], metavar="FIELD",
                   help="re-sample to equal counts per class of FIELD(s), e.g. product_group")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=1, help="examples per forward/backward pass")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--dtype", choices=["auto", "float32", "bfloat16", "float16"], default="auto")
    p.add_argument("--gradient-checkpointing", action="store_true",
                   help="trade speed for memory on large students")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=None, help="stop (and save) after this long")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    data = build(a.labels, a.split, exclude=gold_ids())  # gold rows never trained on
    if a.n_train:
        data = data[:a.n_train]
    if not data:
        raise SystemExit(f"No valid training examples found in {a.labels}")
    balance_counts = None
    if a.balance:
        data, balance_counts = balance_data(data, a.balance, a.seed)
        print(f"balanced by {a.balance}: {balance_counts} -> {len(data):,} rows/epoch", flush=True)
    print(f"{len(data):,} training examples from {a.labels}", flush=True)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    dtype = {"auto": torch.bfloat16 if device in ("cuda", "mps") else torch.float32}.get(a.dtype)
    if dtype is None:
        dtype = getattr(torch, a.dtype)
    print(f"using device: {device} ({dtype})", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(device)
    if a.gradient_checkpointing:
        model.gradient_checkpointing_enable()  # keeps 0.5B-1.5B from exhausting 16 GB VRAM/unified memory
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW((q for q in model.parameters() if q.requires_grad), lr=a.lr)

    encoded = [encode(tok, msgs, a.max_len) for _, msgs in data]
    total_examples = int(len(encoded) * a.epochs)
    batch_size = max(1, a.batch_size)
    opt_steps_total = max(1, (total_examples + batch_size * a.grad_accum - 1) // (batch_size * a.grad_accum))
    sched = torch.optim.lr_scheduler.LambdaLR(  # linear warmup 3%, then linear decay
        opt, lambda s: min(1.0, (s + 1) / max(1, opt_steps_total * 0.03))
        * max(0.0, 1 - s / max(1, opt_steps_total)))

    # One deterministic order per epoch; a fractional epoch uses a prefix of the next shuffle.
    order = []
    while len(order) < total_examples:
        epoch = list(range(len(encoded)))
        random.shuffle(epoch)
        order.extend(epoch)
    order = order[:total_examples]

    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "train_log.jsonl", "w", encoding="utf-8")
    model.train()
    start, running, step, seen, micro = time.time(), [], 0, 0, 0
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i in range(0, total_examples, batch_size):
        chunk = [encoded[j] for j in order[i:i + batch_size]]
        ids, labels, mask = collate(chunk, pad_id)
        loss = model(input_ids=ids.to(device), labels=labels.to(device), attention_mask=mask.to(device)).loss
        if not torch.isfinite(loss):  # safety net: never let one bad example poison the weights
            print(f"skipping micro-batch {i // batch_size}: loss {loss.item()}", flush=True)
            continue
        (loss / a.grad_accum).backward()
        running.extend([loss.item()] * len(chunk))
        seen += len(chunk)
        micro += 1
        if micro % a.grad_accum == 0 or i + batch_size >= total_examples:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if device == "mps":
                torch.mps.empty_cache()
            step += 1
            mins = (time.time() - start) / 60
            rec = {"step": step, "examples": seen, "loss": sum(running) / max(1, len(running)),
                   "minutes": round(mins, 1)}
            running = []
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 5 == 0:
                print(rec, flush=True)
            if a.max_minutes and mins > a.max_minutes:
                print(f"time budget reached after {seen} examples", flush=True)
                break
    log.close()

    model.save_pretrained(a.out / "adapter")
    tok.save_pretrained(a.out / "adapter")
    cfg = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
           "balance_counts": balance_counts,
           "examples_seen": seen, "steps": step, "minutes": round((time.time() - start) / 60, 1),
           "torch": torch.__version__, "device": device, "dtype": str(dtype)}
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2))
    print("saved", a.out, cfg, flush=True)


if __name__ == "__main__":
    main()
