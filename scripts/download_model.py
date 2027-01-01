#!/usr/bin/env python3
"""Download the fine-tuned model from a pinned release and verify every file.

Standard library only, so it runs before the project's dependencies are installed.

  python scripts/download_model.py            # or: make download-model
  python scripts/download_model.py --check    # verify existing files, download nothing

What to download is described by scripts/model_manifest.json: the GitHub release
and the size and SHA-256 of every file, so a changed file is never accepted. Interrupted downloads resume from
<file>.part, and a file only gets its final name after its checksum matches.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "scripts" / "model_manifest.json"
CHUNK = 1024 * 1024
ATTEMPTS = 5
# Spare room required on top of the download itself.
DISK_MARGIN = 200 * 1024 * 1024


class DownloadError(Exception):
    """A problem the user can act on; printed without a traceback."""


class ChecksumError(DownloadError):
    pass


def human(size: float) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def load_manifest(path: Path = MANIFEST) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        name = entry["path"]
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", name):
            raise DownloadError(f"unsafe file name in the model manifest: {name!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
            raise DownloadError(f"invalid SHA-256 for {name} in the model manifest")
    return manifest


def model_dir(manifest: dict) -> Path:
    return ROOT / "models" / manifest["directory"]


def base_url(manifest: dict) -> str:
    """Pinned GitHub release, or a mirror. Checksums are enforced either way."""
    mirror = os.environ.get("RESOLVLY_MODEL_BASE_URL")
    if mirror:
        return mirror.rstrip("/")
    if not re.fullmatch(r"model-v\d+", manifest["release"]):
        raise DownloadError("the model manifest must name an exact release such as model-v1")
    return f"https://github.com/{manifest['repo']}/releases/download/{manifest['release']}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid(path: Path, entry: dict) -> bool:
    return path.is_file() and path.stat().st_size == entry["size"] and sha256(path) == entry["sha256"]


def has_expected_sizes(target: Path, manifest: dict) -> bool:
    """Quick check used at every start; full checksums run on install and update."""
    return all(
        (target / e["path"]).is_file() and (target / e["path"]).stat().st_size == e["size"]
        for e in manifest["files"]
    )


def part_path(path: Path) -> Path:
    return path.with_name(path.name + ".part")


def bytes_needed(target: Path, entries: list[dict]) -> int:
    """Bytes still to download, counting what a previous interrupted run already saved."""
    total = 0
    for entry in entries:
        part = part_path(target / entry["path"])
        have = part.stat().st_size if part.is_file() else 0
        total += max(0, entry["size"] - have)
    return total


def existing_parent(path: Path) -> Path:
    while not path.exists():
        path = path.parent
    return path


def check_disk(target: Path, needed: int) -> None:
    free = shutil.disk_usage(existing_parent(target)).free
    if free < needed:
        raise DownloadError(
            f"not enough disk space: about {human(needed)} needed, {human(free)} free on the drive holding {target}"
        )


def lock_path(target: Path) -> Path:
    return target.with_name(target.name + ".lock")


@contextlib.contextmanager
def only_one_download(target: Path):
    """Two downloads appending to the same .part file would corrupt it. The operating system
    releases this lock when the process ends, even after a crash."""
    with open(lock_path(target), "a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise DownloadError("another download of the model is already running. Let it finish first.") from exc
        yield


class Progress:
    def __init__(self, label: str, total: int):
        self.label, self.total = label, total
        self.tty = sys.stdout.isatty()
        self.last = -1

    def update(self, done: int) -> None:
        percent = int(done * 100 / self.total) if self.total else 100
        step = 1 if self.tty else 25
        if percent // step == self.last:
            return
        self.last = percent // step
        text = f"  {self.label}: {percent}% of {human(self.total)}"
        print(f"\r{text}" if self.tty else text, end="" if self.tty else "\n", flush=True)

    def finish(self) -> None:
        if self.tty:
            print()


def _transfer(url: str, part: Path, entry: dict, timeout: float) -> None:
    """One attempt: continue `part` from its current size."""
    size = entry["size"]
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if have == size:
        return
    request = urllib.request.Request(url, headers={"User-Agent": "resolvly-download"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if have and response.status != 206:
            have = 0  # the server ignored the range and is sending the whole file
        elif have and not response.headers.get("Content-Range", "").startswith(f"bytes {have}-"):
            raise OSError("the server resumed from the wrong position")
        progress = Progress(entry["path"], size)
        with open(part, "ab" if have else "wb") as f:
            while chunk := response.read(CHUNK):
                have += len(chunk)
                if have > size:
                    raise ChecksumError(f"{entry['path']} is larger than expected")
                f.write(chunk)
                progress.update(have)
        progress.finish()
    if have < size:
        raise OSError(f"connection closed after {human(have)} of {human(size)}")


def fetch(url: str, path: Path, entry: dict, *, attempts: int = ATTEMPTS, timeout: float = 30, pause: float = 2) -> None:
    """Download one file with resume and retries; `path` only appears once verified."""
    part = part_path(path)
    resumed = part.exists()
    failures = 0
    while True:
        before = part.stat().st_size if part.exists() else 0
        try:
            _transfer(url, part, entry, timeout)
            if sha256(part) != entry["sha256"]:
                raise ChecksumError(f"{entry['path']} failed its SHA-256 check")
            os.replace(part, path)
            return
        except ChecksumError as exc:
            part.unlink(missing_ok=True)
            if resumed:  # the saved part may have been bad: try once more from zero
                resumed = False
                print("  saved partial download was corrupt; starting this file again", flush=True)
                continue
            raise ChecksumError(
                f"{exc}. The bad download was deleted and nothing was installed. "
                "Try again; if it keeps happening, something between you and the server is changing the file."
            ) from exc
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code not in (408, 429):
                raise DownloadError(f"the server refused {entry['path']} (HTTP {exc.code}) at {url}") from exc
            error: Exception = exc
        except (OSError, http.client.HTTPException) as exc:
            if getattr(exc, "errno", None) == 28:
                raise DownloadError("the disk is full. Free some space and run this again to resume.") from exc
            error = exc
        if part.exists() and part.stat().st_size > before:
            failures = 0  # a flaky connection that still makes progress may keep going
        failures += 1
        if failures >= attempts:
            raise DownloadError(
                f"could not download {entry['path']}: {error}\n"
                "Check your internet connection and run the same command again; it will resume."
            ) from error
        print(f"  connection problem ({error}); retrying", flush=True)
        time.sleep(pause * failures)


def download(manifest: dict, target: Path, *, extra_space: int = 0, **options) -> bool:
    """Make `target` match the manifest. Returns False when everything was already valid."""
    missing = [e for e in manifest["files"] if not is_valid(target / e["path"], e)]
    if not missing:
        print(f"Model already downloaded and verified: {target}")
        return False
    url = base_url(manifest)
    needed = bytes_needed(target, missing)
    check_disk(target, needed + DISK_MARGIN + extra_space)
    print(f"Downloading the model ({human(needed)}) to {target}", flush=True)
    target.mkdir(parents=True, exist_ok=True)
    with only_one_download(target):
        for entry in missing:
            fetch(f"{url}/{entry['path']}", target / entry["path"], entry, **options)
    print("Model downloaded and verified.")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify the Resolvly model.")
    parser.add_argument("--check", action="store_true", help="only verify existing files")
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest()
        target = model_dir(manifest)
        if args.check:
            bad = [e["path"] for e in manifest["files"] if not is_valid(target / e["path"], e)]
            print("Missing or invalid: " + ", ".join(bad) if bad else f"All files are valid: {target}")
            return 1 if bad else 0
        download(manifest, target)
    except DownloadError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to resume.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
