#!/usr/bin/env python3
"""Install and run Resolvly on this computer (macOS, Linux, Windows).

Normally started through the launcher in the repository root, which makes sure uv exists:
  macOS / Linux:  ./resolvly install      Windows:  .\\resolvly.cmd install
Commands: install, start, update, uninstall, download-model.

Standard library only. Everything it creates lives in .local/ (Python environment, settings,
logs) and models/<model name>/. It never reads or writes .env, which belongs to Docker Compose.
The service listens on 127.0.0.1 only and needs no API key.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download_model as dm  # noqa: E402

ROOT = dm.ROOT
LOCAL = ROOT / ".local"
VENV = LOCAL / "venv"
CONFIG = LOCAL / "config.json"
SERVER_LOG = LOCAL / "logs" / "server.log"
HOST = "127.0.0.1"
PORT = 8000
PYTHON = "3.11"
GB = 10**9
# Installed size of the Python packages plus room for uv's download cache.
DEPS_SPACE = {"model": 3 * GB, "model-cuda": 12 * GB, "demo": 1 * GB}
# The loaded model uses about 2.5 GB. "4 GB" computers report slightly less than 4 GB.
MIN_MEMORY = int(3.5 * GB)
LOW_MEMORY = int(7 * GB)
READY_TIMEOUT = 300
DEMO_LABEL = "DEMO MODE: answers come from simple keyword rules, NOT the trained model"
LAUNCHER = ".\\resolvly.cmd" if os.name == "nt" else "./resolvly"

SetupError = dm.DownloadError


def ask(question: str, default: bool = False) -> bool:
    try:
        answer = input(f"{question} {'[Y/n]' if default else '[y/N]'} ").strip().lower()
    except EOFError:
        print()
        return False  # nobody is there to answer
    return default if not answer else answer in {"y", "yes"}


# --------------------------------------------------------------------------- checks


def total_memory() -> int | None:
    try:
        if os.name == "nt":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in ("total", "b", "c", "d", "e", "f", "g")
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return status.total
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


def check_memory() -> None:
    memory = total_memory()
    if memory is None:
        print("Could not read this computer's memory size; the model needs about 2.5 GB free.")
    elif memory < MIN_MEMORY:
        raise SetupError(
            f"the model needs a computer with at least 4 GB of memory; this one has {dm.human(memory)}.\n"
            f"Demo mode works here: {LAUNCHER} install --demo"
        )
    elif memory < LOW_MEMORY:
        print(f"Note: this computer has {dm.human(memory)} of memory. Close large apps; the model uses about 2.5 GB.")


def check_platform() -> None:
    """PyTorch, which runs the model, only ships for these systems."""
    machine = platform.machine().lower()
    problem = None
    if sys.platform == "darwin":
        if machine != "arm64":
            problem = "the model needs a Mac with Apple silicon (M1 or later)"
        elif int((platform.mac_ver()[0] or "0").split(".")[0]) < 14:
            problem = "the model needs macOS 14 or later"
    elif os.name == "nt":
        if machine not in {"amd64", "x86_64"}:
            problem = "the model needs 64-bit Windows on an Intel or AMD processor"
    elif machine not in {"x86_64", "aarch64", "arm64"}:
        problem = f"the model does not run on {machine} processors"
    if problem:
        raise SetupError(f"{problem}.\nDemo mode works here: {LAUNCHER} install --demo")


def port_in_use(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex((HOST, port)) == 0:
            return True
    with socket.socket() as probe:
        if os.name == "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((HOST, port))
        except OSError:
            return True
    return False


def get_json(url: str) -> dict | None:
    # Never send localhost requests through a proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=3) as response:
            body = json.loads(response.read())
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def running_here(port: int) -> dict | None:
    """Service info when a local Resolvly already answers on this port."""
    info = get_json(f"http://{HOST}:{port}/api/v1/schema")
    return info if info and info.get("runs_locally") is True else None


def check_port(port: int) -> None:
    if port_in_use(port):
        raise SetupError(
            f"port {port} is already used by another program.\n"
            f"Close that program, or use a different port: {LAUNCHER} start --port {port + 1 if port < 65535 else port - 1}"
        )


# --------------------------------------------------------------------------- install


def uv_path() -> str:
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        raise SetupError(f"uv was not found. Start through the launcher instead: {LAUNCHER} install")
    return uv


def run(command: list[str], env: dict | None = None) -> None:
    try:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        raise SetupError(
            f"this step failed: {' '.join(command[1:3])} (see the messages above).\n"
            "Check your internet connection and run the same command again; it is safe to repeat."
        ) from exc


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def cpu_requirements(exported: str) -> str:
    """Drop the CUDA-only packages PyTorch pulls in on Linux (same filter as the Dockerfile)."""
    return "".join(
        line for line in exported.splitlines(keepends=True) if not re.match(r"(nvidia-|cuda-|triton)", line)
    )


def install_dependencies(mode: str, cuda: bool) -> None:
    uv = uv_path()
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(VENV)}
    env.pop("VIRTUAL_ENV", None)
    groups = ["--no-default-groups", "--group", "demo" if mode == "demo" else "ml"]
    print("Installing Python packages...", flush=True)
    if mode == "demo" or cuda or not sys.platform.startswith("linux"):
        # PyTorch from PyPI is already CPU-only on Windows and uses the built-in GPU on a Mac.
        run([uv, "sync", "--frozen", "--python", PYTHON, *groups], env)
        return
    requirements = LOCAL / "requirements-cpu.txt"
    if not venv_python().exists():
        run([uv, "venv", "--clear", "--python", PYTHON, str(VENV)], env)
    run([uv, "export", "--quiet", "--frozen", *groups, "--no-hashes", "--no-emit-project",
         "--output-file", str(requirements)], env)
    requirements.write_text(cpu_requirements(requirements.read_text(encoding="utf-8")), encoding="utf-8")
    run([uv, "pip", "sync", "--python", str(venv_python()), "--torch-backend", "cpu", str(requirements)], env)


def read_config() -> dict:
    try:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        return config if config.get("mode") in {"model", "demo"} else {}
    except (OSError, ValueError, AttributeError):
        return {}


def choose_mode(args, manifest: dict) -> str:
    if args.demo or args.model:
        return "demo" if args.demo else "model"
    saved = read_config().get("mode")
    if saved:
        return saved
    if args.yes:
        return "model"
    size = dm.human(sum(e["size"] for e in manifest["files"]))
    print(f"How do you want to run Resolvly?\n"
          f"  1) The real model ({size} download, about 2.5 GB of memory)\n"
          f"  2) Demo mode (small download; simple keyword rules, NOT the trained model)")
    try:
        answer = input("Choose 1 or 2 [1]: ").strip() or "1"
    except EOFError:
        raise SetupError("no answer received. Add --yes for the real model or --demo for demo mode.") from None
    if answer not in {"1", "2"}:
        raise SetupError("please answer 1 or 2")
    return "model" if answer == "1" else "demo"


def install(args) -> int:
    running = running_here(args.port)
    if running:
        print(f"Resolvly is already running at http://{HOST}:{args.port}/\n"
              "To reinstall, stop it first (Ctrl+C in its window) and run this again.")
        open_browser(args)
        return 0
    if not args.no_start:
        check_port(args.port)  # before any long download
    manifest = dm.load_manifest()
    target = dm.model_dir(manifest)
    mode = choose_mode(args, manifest)
    cuda = args.cuda or (not args.cpu and bool(read_config().get("cuda")))
    deps = 0 if venv_python().exists() else DEPS_SPACE["model-cuda" if cuda and mode == "model" else mode]
    if mode == "demo":
        print(DEMO_LABEL)
        dm.check_disk(LOCAL, deps)
    else:
        check_platform()
        check_memory()
        # Model first: it is the step most likely to be interrupted, and it can resume.
        dm.download(manifest, target, extra_space=deps)
        dm.check_disk(LOCAL, deps)
    LOCAL.mkdir(exist_ok=True)
    install_dependencies(mode, cuda)
    CONFIG.write_text(json.dumps({"mode": mode, "cuda": cuda}) + "\n", encoding="utf-8")
    print(f"Installed. Start it any time with: {LAUNCHER} start")
    return 0 if args.no_start else start(args)


# --------------------------------------------------------------------------- start


def server_env(mode: str, target: Path) -> dict:
    env = {**os.environ, "LOCAL_MODE": "1", "REQUEST_LOG": str(LOCAL / "logs" / "requests.jsonl"),
           "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1"}
    # Settings meant for a hosted deployment must not leak in from the user's shell.
    for name in ("API_KEY", "API_KEYS", "MODEL_DIR", "CORS_ORIGINS", "VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    env["DEMO_MODE"] = "1" if mode == "demo" else "0"
    if mode == "model":
        env["MODEL_DIR"] = target.relative_to(ROOT).as_posix()  # relative: shown by /health
    return env


def open_browser(args) -> None:
    if not args.no_browser:
        webbrowser.open(f"http://{HOST}:{args.port}/")


def log_tail(lines: int = 15) -> str:
    try:
        return "\n".join(SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def wait_ready(server: subprocess.Popen, port: int, timeout: float = READY_TIMEOUT) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SetupError(f"the service stopped while starting. Last log lines:\n{log_tail()}\nFull log: {SERVER_LOG}")
        info = get_json(f"http://{HOST}:{port}/ready")
        if info and info.get("status") == "ready":
            return
        time.sleep(0.5)
    raise SetupError(f"the service was not ready after {timeout:.0f} seconds. Last log lines:\n{log_tail()}\n"
                     f"Full log: {SERVER_LOG}")


def exit_on_sigterm(*_args) -> None:
    # Ignore repeats: uv forwards its own copy, and a second exit inside `finally` would
    # abandon the server before it is stopped.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    sys.exit(0)


def start(args) -> int:
    running = running_here(args.port)
    if running:
        print(f"Resolvly is already running at http://{HOST}:{args.port}/")
        open_browser(args)
        return 0
    config = read_config()
    if not config or not venv_python().exists():
        raise SetupError(f"Resolvly is not installed yet. Run: {LAUNCHER} install")
    mode = "demo" if args.demo else config["mode"]
    manifest = dm.load_manifest()
    target = dm.model_dir(manifest)
    if mode == "model" and not dm.has_expected_sizes(target, manifest):
        raise SetupError(f"the model files are missing or incomplete. Run: {LAUNCHER} install")
    check_port(args.port)
    SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
    print(DEMO_LABEL if mode == "demo" else "Loading the model (usually under a minute)...", flush=True)
    command = [str(venv_python()), "-m", "uvicorn", "serve.app:app", "--host", HOST, "--port", str(args.port),
               "--no-server-header", "--no-proxy-headers", "--no-access-log"]
    signal.signal(signal.SIGTERM, exit_on_sigterm)  # so `finally` stops the server too
    with open(SERVER_LOG, "w", encoding="utf-8") as log:
        server = subprocess.Popen(command, cwd=ROOT, env=server_env(mode, target),
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(server, args.port)
        print(f"Resolvly is running at http://{HOST}:{args.port}/\nIt runs only on this computer. "
              "Keep this window open; press Ctrl+C to stop.", flush=True)
        open_browser(args)
        code = server.wait()
        raise SetupError(f"the service stopped unexpectedly (code {code}). Last log lines:\n{log_tail()}")
    except KeyboardInterrupt:
        print("\nStopping...")
        return 0
    finally:
        for name in (signal.SIGTERM, signal.SIGINT):
            signal.signal(name, signal.SIG_IGN)  # impatient repeats must not interrupt the cleanup
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


# --------------------------------------------------------------------------- update / uninstall


def git(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True)


def refuse_if_running(port: int) -> None:
    if running_here(port):
        raise SetupError("Resolvly is running. Stop it first (Ctrl+C in its window), then run this again.")


def update(args) -> int:
    refuse_if_running(args.port)
    if not read_config():
        raise SetupError(f"Resolvly is not installed yet. Run: {LAUNCHER} install")
    if not (ROOT / ".git").exists() or not shutil.which("git"):
        raise SetupError("this copy was not made with git, so it cannot update itself.\n"
                         "Download the new version and run its installer.")
    if git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        raise SetupError("you have changed project files. Commit or undo those changes, then update again.")
    print("Getting the latest version...", flush=True)
    pulled = git("pull", "--ff-only")
    if pulled.returncode:
        raise SetupError(f"could not get the latest version:\n{pulled.stderr.strip()}")
    # Run the new version's installer: it refreshes packages and, if it changed, the model.
    command = [sys.executable, str(ROOT / "scripts" / "local_app.py"), "install", "--yes", "--no-start",
               "--port", str(args.port)]
    return subprocess.run(command, cwd=ROOT).returncode


def folder_size(path: Path) -> int:
    return sum(f.lstat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def uninstall(args) -> int:
    refuse_if_running(args.port)
    manifest = dm.load_manifest()
    target = dm.model_dir(manifest)
    # Only files the downloader creates; anything else in the model folder is left alone.
    names = [e["path"] for e in manifest["files"]]
    model_files = [p for n in names for p in (target / n, dm.part_path(target / n)) if p.is_file()]
    removed = False
    if LOCAL.is_dir():
        print(f"{LOCAL}\n  Python packages, settings and your local request log ({dm.human(folder_size(LOCAL))})")
        if ask("Delete this folder?"):
            shutil.rmtree(LOCAL)
            removed = True
    if model_files:
        print(f"{target}\n  The downloaded model ({dm.human(sum(p.stat().st_size for p in model_files))})")
        if ask("Delete the model?"):
            for path in model_files:
                path.unlink()
            if not any(target.iterdir()):
                target.rmdir()
                dm.lock_path(target).unlink(missing_ok=True)
            removed = True
    if not removed:
        print("Nothing was deleted.")
        return 0
    print(f"Done. The project folder, any .env file and uv were left in place.\n"
          f"To remove everything, delete this folder yourself: {ROOT}")
    return 0


# --------------------------------------------------------------------------- command line


def port_number(text: str) -> int:
    if not text.isdigit() or not 1 <= int(text) <= 65535:
        raise argparse.ArgumentTypeError("must be a number between 1 and 65535")
    return int(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=LAUNCHER, description="Run Resolvly on your own computer.")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--port", type=port_number, default=PORT, help=f"port to use (default {PORT})")
    runs = argparse.ArgumentParser(add_help=False)
    runs.add_argument("--no-browser", action="store_true", help="do not open the browser")

    p = commands.add_parser("install", parents=[common, runs], help="install, then start")
    p.add_argument("--yes", action="store_true", help="accept the defaults without asking")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="keyword rules instead of the model; small download")
    mode.add_argument("--model", action="store_true", help="the real model (default)")
    device = p.add_mutually_exclusive_group()
    device.add_argument("--cuda", action="store_true", help="Linux with an NVIDIA GPU: multi-GB CUDA packages")
    device.add_argument("--cpu", action="store_true", help="CPU-only packages (default)")
    p.add_argument("--no-start", action="store_true", help="install only")
    p.set_defaults(run=install)

    p = commands.add_parser("start", parents=[common, runs], help="start and open the browser")
    p.add_argument("--demo", action="store_true", help="use demo mode this time")
    p.set_defaults(run=start)

    commands.add_parser("update", parents=[common], help="get the latest version").set_defaults(run=update)
    commands.add_parser("uninstall", parents=[common], help="remove what was installed; asks first"
                        ).set_defaults(run=uninstall)
    commands.add_parser("download-model", help="download and verify the model only"
                        ).set_defaults(run=lambda _args: dm.main([]))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except SetupError as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Nothing is broken; run the same command again to continue.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
