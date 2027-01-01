"""Model downloader, local installer and launchers. No internet, model or dependencies needed."""

import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import namedtuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import download_model as dm  # noqa: E402
import local_app as app  # noqa: E402

WEIGHTS = bytes(range(256)) * 4096  # 1 MiB
FILES = {"config.json": b'{"a": 1}', "model.safetensors": WEIGHTS}
Usage = namedtuple("Usage", "total used free")


def make_manifest(**changes):
    files = [{"path": n, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()} for n, b in FILES.items()]
    return {"repo": "x/y", "release": "model-v1", "directory": "m", "files": files, **changes}


@pytest.fixture
def server(monkeypatch):
    """Range-capable file server. `cut` drops that many responses half way; `ranges` can be disabled."""

    class Handler(BaseHTTPRequestHandler):
        files, requests, cut, ranges = dict(FILES), [], 0, True

        def do_GET(self):
            name, wanted = self.path.lstrip("/"), self.headers.get("Range")
            Handler.requests.append((name, wanted))
            if name not in Handler.files:
                self.send_error(404)
                return
            body, begin = Handler.files[name], 0
            if wanted and Handler.ranges:
                begin = int(re.fullmatch(r"bytes=(\d+)-", wanted)[1])
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {begin}-{len(body) - 1}/{len(body)}")
            else:
                self.send_response(200)
            body = body[begin:]
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if Handler.cut and name == "model.safetensors":
                Handler.cut -= 1
                body = body[: len(body) // 2]
                self.close_connection = True
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True).start()
    monkeypatch.setenv("RESOLVLY_MODEL_BASE_URL", f"http://127.0.0.1:{httpd.server_port}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield Handler
    httpd.shutdown()
    httpd.server_close()


# --------------------------------------------------------------------------- download


def test_download_verifies_then_skips_when_files_are_valid(tmp_path, server):
    target = tmp_path / "m"
    assert dm.download(make_manifest(), target) is True
    assert {p.name: p.read_bytes() for p in target.iterdir()} == FILES  # and no .part files
    server.requests.clear()
    assert dm.download(make_manifest(), target) is False
    assert server.requests == []


def test_interrupted_download_resumes_from_the_saved_part(tmp_path, server):
    target = tmp_path / "m"
    server.cut = 1
    with pytest.raises(dm.DownloadError, match="it will resume"):
        dm.download(make_manifest(), target, attempts=1, pause=0)
    half = len(WEIGHTS) // 2
    assert (target / "model.safetensors.part").stat().st_size == half
    assert not (target / "model.safetensors").exists()

    server.requests.clear()
    dm.download(make_manifest(), target)
    assert server.requests == [("model.safetensors", f"bytes={half}-")]  # config.json is not fetched again
    assert (target / "model.safetensors").read_bytes() == WEIGHTS


def test_dropped_connections_are_retried_automatically(tmp_path, server):
    server.cut = 3
    dm.download(make_manifest(), tmp_path, attempts=2, pause=0)  # progress resets the retry count
    assert (tmp_path / "model.safetensors").read_bytes() == WEIGHTS


def test_server_without_range_support_restarts_cleanly(tmp_path, server):
    server.ranges = False
    (tmp_path / "model.safetensors.part").write_bytes(WEIGHTS[:1000])
    dm.download(make_manifest(), tmp_path)
    assert (tmp_path / "model.safetensors").read_bytes() == WEIGHTS


def test_bad_checksum_is_rejected_and_not_installed(tmp_path, server):
    server.files["model.safetensors"] = b"x" + WEIGHTS[1:]  # same size, different content
    with pytest.raises(dm.ChecksumError, match="SHA-256"):
        dm.download(make_manifest(), tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]


def test_corrupt_saved_part_is_discarded_and_downloaded_again(tmp_path, server):
    (tmp_path / "model.safetensors.part").write_bytes(b"garbage" * 100)
    dm.download(make_manifest(), tmp_path)
    assert (tmp_path / "model.safetensors").read_bytes() == WEIGHTS


def test_damaged_installed_file_is_replaced(tmp_path, server):
    dm.download(make_manifest(), tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"\0" * len(WEIGHTS))
    server.requests.clear()
    assert dm.download(make_manifest(), tmp_path) is True
    assert [name for name, _ in server.requests] == ["model.safetensors"]
    assert (tmp_path / "model.safetensors").read_bytes() == WEIGHTS


def test_second_simultaneous_download_is_refused(tmp_path, server):
    target = tmp_path / "m"
    target.mkdir()
    with dm.only_one_download(target):
        with pytest.raises(dm.DownloadError, match="already running"):
            dm.download(make_manifest(), target)
    assert server.requests == []
    assert dm.download(make_manifest(), target) is True  # released afterwards


def test_low_disk_space_stops_before_downloading(tmp_path, server, monkeypatch):
    monkeypatch.setattr(dm.shutil, "disk_usage", lambda _p: Usage(10**9, 10**9, 1000))
    with pytest.raises(dm.DownloadError, match="not enough disk space"):
        dm.download(make_manifest(), tmp_path / "new" / "m")
    assert server.requests == [] and not (tmp_path / "new").exists()


def test_missing_file_on_server_is_a_clear_error(tmp_path, server):
    del server.files["model.safetensors"]
    with pytest.raises(dm.DownloadError, match="HTTP 404"):
        dm.download(make_manifest(), tmp_path, pause=0)


def test_release_must_be_exact(monkeypatch):
    monkeypatch.delenv("RESOLVLY_MODEL_BASE_URL", raising=False)
    assert dm.base_url(make_manifest()) == "https://github.com/x/y/releases/download/model-v1"
    for moving in ("latest", "main", "model-v1/../latest"):
        with pytest.raises(dm.DownloadError, match="exact release"):
            dm.base_url(make_manifest(release=moving))


def test_manifest_rejects_paths_outside_the_model_folder(tmp_path):
    for name in ("../evil", "/etc/passwd", "a/b", "..", "a\\b"):
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(make_manifest(files=[{"path": name, "size": 1, "sha256": "0" * 64}])))
        with pytest.raises(dm.DownloadError, match="unsafe file name"):
            dm.load_manifest(path)


def test_shipped_manifest_is_complete():
    manifest = dm.load_manifest()
    assert {"config.json", "tokenizer.json", "chat_template.jinja", "model.safetensors", "LICENSE"} <= {
        e["path"] for e in manifest["files"]
    }
    assert re.fullmatch(r"model-v\d+", manifest["release"])


# --------------------------------------------------------------------------- installer


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point the installer at a temporary project and record the commands it would run."""
    local = tmp_path / ".local"
    for name, value in {"ROOT": tmp_path, "LOCAL": local, "VENV": local / "venv", "CONFIG": local / "config.json",
                        "SERVER_LOG": local / "logs" / "server.log"}.items():
        monkeypatch.setattr(app, name, value)
    monkeypatch.setattr(dm, "ROOT", tmp_path)
    monkeypatch.setattr(dm, "load_manifest", lambda: make_manifest())
    monkeypatch.setattr(app, "uv_path", lambda: "uv")
    monkeypatch.setattr(app, "check_platform", lambda: None)
    monkeypatch.setattr(app, "total_memory", lambda: 16 * app.GB)
    monkeypatch.setattr(app, "running_here", lambda _port: None)
    monkeypatch.setattr(dm.shutil, "disk_usage", lambda _p: Usage(10**12, 0, 10**12))
    commands = []

    def fake_run(command, env=None):
        commands.append((command, env))
        python = app.venv_python()
        python.parent.mkdir(parents=True, exist_ok=True)
        python.touch()
        if "--output-file" in command:
            Path(command[-1]).write_text("torch==2.15.0\nnvidia-cublas==1\ncuda-x==1\ntriton==3\nfastapi==0.165.0\n")

    monkeypatch.setattr(app, "run", fake_run)
    return namedtuple("Sandbox", "root commands")(tmp_path, commands)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def install(*args):
    return app.main(["install", "--yes", "--no-start", *args])


def test_install_is_repeatable_and_never_touches_env(sandbox, server):
    env_file = sandbox.root / ".env"
    env_file.write_text("API_KEY=keep-me\n")
    assert install() == 0 and install() == 0
    assert env_file.read_text() == "API_KEY=keep-me\n"
    assert json.loads(app.CONFIG.read_text()) == {"mode": "model", "cuda": False}
    assert (sandbox.root / "models" / "m" / "model.safetensors").read_bytes() == WEIGHTS
    assert len([n for n, _ in server.requests if n == "model.safetensors"]) == 1


def test_demo_install_skips_the_model_and_pytorch(sandbox, server, capsys):
    assert install("--demo") == 0
    assert server.requests == [] and not (sandbox.root / "models").exists()
    command, env = sandbox.commands[0]
    assert command[command.index("--group") + 1] == "demo" and "ml" not in command
    assert env["UV_PROJECT_ENVIRONMENT"] == str(app.VENV)  # never the developer's .venv
    assert "NOT the trained model" in capsys.readouterr().out
    assert install() == 0  # a later plain install keeps the chosen mode
    assert json.loads(app.CONFIG.read_text())["mode"] == "demo"


def test_linux_installs_cpu_pytorch_by_default_and_cuda_only_on_request(sandbox, server, monkeypatch):
    monkeypatch.setattr(app.sys, "platform", "linux")
    assert install() == 0
    last = sandbox.commands[-1][0]
    assert last[1:3] == ["pip", "sync"] and last[last.index("--torch-backend") + 1] == "cpu"
    assert (app.LOCAL / "requirements-cpu.txt").read_text() == "torch==2.15.0\nfastapi==0.165.0\n"

    sandbox.commands.clear()
    assert install("--cuda") == 0
    assert [c[1] for c, _ in sandbox.commands] == ["sync"]


def test_low_memory_and_low_disk_stop_the_install(sandbox, server, monkeypatch, capsys):
    monkeypatch.setattr(app, "total_memory", lambda: 2 * app.GB)
    assert install() == 1
    assert "at least 4 GB of memory" in capsys.readouterr().err
    monkeypatch.setattr(app, "total_memory", lambda: 16 * app.GB)
    # Enough for the model but not for the Python packages as well.
    monkeypatch.setattr(dm.shutil, "disk_usage", lambda _p: Usage(10**12, 0, app.GB))
    assert install() == 1
    assert "not enough disk space" in capsys.readouterr().err
    assert server.requests == [] and sandbox.commands == []


def test_port_in_use_stops_before_any_download(sandbox, server, capsys):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert app.main(["install", "--yes", "--port", str(port)]) == 1
    error = capsys.readouterr().err
    assert f"port {port} is already used" in error and "--port" in error
    assert server.requests == [] and sandbox.commands == []
    assert app.port_in_use(free_port()) is False


def test_install_when_already_running_changes_nothing(sandbox, monkeypatch, capsys):
    monkeypatch.setattr(app, "running_here", lambda _port: {"runs_locally": True})
    opened = []
    monkeypatch.setattr(app.webbrowser, "open", opened.append)
    assert app.main(["install", "--yes"]) == 0
    assert "already running" in capsys.readouterr().out
    assert opened == ["http://127.0.0.1:8000/"] and sandbox.commands == []


def test_start_requires_install_and_complete_model(sandbox, server, capsys):
    assert app.main(["start"]) == 1
    assert "not installed yet" in capsys.readouterr().err
    install()
    (sandbox.root / "models" / "m" / "config.json").unlink()
    assert app.main(["start"]) == 1
    assert "missing or incomplete" in capsys.readouterr().err


def test_server_environment_is_local_and_ignores_hosted_settings(sandbox, monkeypatch):
    for name in ("API_KEY", "API_KEYS", "CORS_ORIGINS", "MODEL_DIR"):
        monkeypatch.setenv(name, "from-the-shell")
    env = app.server_env("model", sandbox.root / "models" / "m")
    assert env["LOCAL_MODE"] == "1" and env["DEMO_MODE"] == "0" and env["MODEL_DIR"] == "models/m"
    assert not {"API_KEY", "API_KEYS", "CORS_ORIGINS"} & set(env)
    demo = app.server_env("demo", sandbox.root / "models" / "m")
    assert demo["DEMO_MODE"] == "1" and "MODEL_DIR" not in demo
    assert app.HOST == "127.0.0.1"


def test_start_reports_a_crashing_service_with_its_log(sandbox, capsys, monkeypatch):
    app.SERVER_LOG.parent.mkdir(parents=True)
    app.SERVER_LOG.write_text("ImportError: something broke\n")
    with subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"]) as process:
        with pytest.raises(app.SetupError, match="something broke"):
            app.wait_ready(process, free_port(), timeout=20)


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT"])
def test_repeated_stop_signals_never_orphan_the_server(tmp_path, name):
    """uv forwards signals it also receives, and people press Ctrl+C more than once."""
    driver = f"""
import signal, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, {str(ROOT / "scripts")!r})
import local_app as app
signal.signal(signal.SIGINT, signal.default_int_handler)
app.SERVER_LOG = Path({str(tmp_path / "server.log")!r})
app.running_here = lambda port: None
app.read_config = lambda: {{"mode": "demo"}}
app.venv_python = lambda: Path(sys.executable)
app.check_port = lambda port: None
def wait_ready(server, port):
    while "up" not in app.log_tail():
        time.sleep(0.01)
    print("pid", server.pid, flush=True)
app.wait_ready = wait_ready
popen = subprocess.Popen
def slow_to_stop(command, **options):
    code = "import signal,time; signal.signal(signal.SIGTERM, lambda *_: (time.sleep(1), exit())); print('up', flush=True); time.sleep(60)"
    return popen([sys.executable, "-c", code], **options)
app.subprocess.Popen = slow_to_stop
sys.exit(app.main(["start", "--no-browser"]))
"""
    with subprocess.Popen([sys.executable, "-c", driver], stdout=subprocess.PIPE, text=True) as process:
        pid = next(int(line.split()[1]) for line in process.stdout if line.startswith("pid "))
        for _ in range(5):
            if process.poll() is None:
                process.send_signal(getattr(signal, name))
            time.sleep(0.03)
        assert process.wait(timeout=20) == 0
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_uninstall_asks_and_keeps_everything_by_default(sandbox, server, monkeypatch, capsys):
    install()
    for answer in ("", "n"):
        monkeypatch.setattr("builtins.input", lambda _prompt, a=answer: a)
        assert app.main(["uninstall"]) == 0
        assert "Nothing was deleted" in capsys.readouterr().out

    def no_terminal(_prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", no_terminal)
    assert app.main(["uninstall"]) == 0
    assert app.VENV.exists() and (sandbox.root / "models" / "m" / "model.safetensors").exists()
    with pytest.raises(SystemExit):  # there is deliberately no way to skip the questions
        app.main(["uninstall", "--yes"])


def test_uninstall_deletes_only_what_was_installed(sandbox, server, monkeypatch):
    install()
    (sandbox.root / ".env").write_text("x")
    mine = sandbox.root / "models" / "m" / "my-notes.txt"
    mine.write_text("keep")
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert app.main(["uninstall"]) == 0
    assert not app.LOCAL.exists() and (sandbox.root / ".env").exists()
    assert [p.name for p in mine.parent.iterdir()] == ["my-notes.txt"]


def test_update_refuses_local_changes(sandbox, server, capsys):
    install()
    assert app.main(["update"]) == 1
    assert "not made with git" in capsys.readouterr().err
    subprocess.run(["git", "init", "-q"], cwd=sandbox.root, check=True)
    (sandbox.root / "file.txt").write_text("x")
    subprocess.run(["git", "add", "file.txt"], cwd=sandbox.root, check=True)
    assert app.main(["update"]) == 1
    assert "changed project files" in capsys.readouterr().err


# --------------------------------------------------------------------------- launchers


@pytest.mark.skipif(os.name == "nt", reason="POSIX launcher")
def test_posix_launcher_asks_before_installing_uv(tmp_path):
    shutil.copy(ROOT / "resolvly", tmp_path / "resolvly")
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "dirname").symlink_to(shutil.which("dirname"))
    env = {"PATH": str(tools), "HOME": str(tmp_path)}  # no uv, curl or wget
    result = subprocess.run(["/bin/sh", str(tmp_path / "resolvly"), "install"], env=env, input="n\n",
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "[y/N]" in result.stdout and "uv was not installed" in result.stderr


def test_launchers_are_consistent_and_keep_their_line_endings():
    posix = (ROOT / "resolvly").read_bytes()
    windows = (ROOT / "resolvly.cmd").read_bytes()
    assert posix.startswith(b"#!/bin/sh\n") and b"\r" not in posix
    assert windows.count(b"\r\n") == windows.count(b"\n")
    # Without this, installing uv fails when the launcher is started from PowerShell 7.
    assert windows.index(b'set "PSModulePath="') < windows.index(b"powershell -NoProfile")
    versions = {re.search(rb'UV_VERSION=([\d.]+)', text)[1] for text in (posix, windows)}
    dockerfile = (ROOT / "Dockerfile").read_bytes()
    assert versions == {re.search(rb"astral-sh/uv:([\d.]+)", dockerfile)[1]}
    attributes = (ROOT / ".gitattributes").read_text()
    assert "resolvly text eol=lf" in attributes and "*.cmd text eol=crlf" in attributes
