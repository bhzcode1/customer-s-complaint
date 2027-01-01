#!/usr/bin/env python3
"""Maintainers: build the model release folder and refresh scripts/model_manifest.json.

  uv run --group ml python scripts/prepare_model.py \\
      --source models/qwen7b_student_05b_balanced/merged --dtype bf16 --release model-v1

Writes models/<directory>/ (git-ignored) and never changes --source. Then publish the folder:
  gh release create model-v1 --latest=false models/<directory>/*
Use a new release name whenever the files change; installed copies check every SHA-256.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download_model as dm  # noqa: E402

CARD = dm.ROOT / "docs" / "model"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")


def build(source: Path, dtype: str, repo: str, release: str, directory: str) -> None:
    import torch
    from safetensors.torch import load_file, save_file

    target = dm.ROOT / "models" / directory
    if target.resolve() == source.resolve():
        raise SystemExit("--source must not be the output folder")
    target.mkdir(parents=True, exist_ok=True)
    tensors = load_file(source / "model.safetensors")
    if dtype == "bf16":
        tensors = {name: t.to(torch.bfloat16).contiguous() for name, t in tensors.items()}
    save_file(tensors, target / "model.safetensors", metadata={"format": "pt"})
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config["dtype"] = {"bf16": "bfloat16", "fp32": "float32"}[dtype]
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for name in TOKENIZER_FILES:
        shutil.copyfile(source / name, target / name)
    for name in ("README.md", "LICENSE"):
        shutil.copyfile(CARD / name, target / name)
    # The README is left out of the manifest so the card can be edited without a new app release.
    names = ["config.json", *TOKENIZER_FILES, "LICENSE", "model.safetensors"]
    files = [{"path": n, "size": (target / n).stat().st_size, "sha256": dm.sha256(target / n)} for n in names]
    manifest = {"repo": repo, "release": release, "directory": directory, "dtype": dtype, "files": files}
    dm.MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{target}: {dm.human(sum(f['size'] for f in files))}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--repo", default="bhzcode1/resolvly")
    p.add_argument("--release", required=True, help="GitHub release name, e.g. model-v1")
    p.add_argument("--directory", default="resolvly-complaint-0.5b")
    a = p.parse_args()
    build(a.source, a.dtype, a.repo, a.release, a.directory)


if __name__ == "__main__":
    main()
