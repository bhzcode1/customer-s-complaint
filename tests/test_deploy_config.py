"""Static checks on deployment/CI configuration so regressions fail in pytest.

Docker is not available in every development environment; these tests keep the Dockerfile,
compose file, env template, ignore files, Makefile, CI workflow and smoke script wired
together. The CI workflow additionally builds the image and runs the smoke script.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
COMPOSE = (ROOT / "compose.yaml").read_text(encoding="utf-8")
ENV_EXAMPLE = (ROOT / ".env.example").read_text(encoding="utf-8")
DOCKERIGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8")
GITIGNORE = (ROOT / ".gitignore").read_text(encoding="utf-8")
MAKEFILE = (ROOT / "Makefile").read_text(encoding="utf-8")
CI = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
SMOKE = (ROOT / "scripts" / "smoke_test.py").read_text(encoding="utf-8")
APP = (ROOT / "serve" / "app.py").read_text(encoding="utf-8")


def _ignore_lines(text: str) -> set[str]:
    return {line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")}


def test_dockerfile_is_production_hardened():
    assert DOCKERFILE.startswith("FROM python:3.11-slim")
    assert "ghcr.io/astral-sh/uv:0.14.0" in DOCKERFILE
    assert "uv export --frozen --no-dev --group ml" in DOCKERFILE
    # CPU-only PyTorch: the lockfile's Linux torch wheel otherwise drags in multi-GB CUDA packages.
    assert "--torch-backend cpu" in DOCKERFILE
    assert "grep -vE '^(nvidia-|cuda-|triton)'" in DOCKERFILE
    users = re.findall(r"^USER\s+(\S+)", DOCKERFILE, re.M)
    assert users and users[-1] == "appuser" and "root" not in users
    assert "EXPOSE 8000" in DOCKERFILE
    assert "--no-server-header" in DOCKERFILE
    for env in ("EAGER_LOAD=1", "DOCS_ENABLED=0", "MAX_BODY_BYTES=262144", "QUEUE_TIMEOUT_SECONDS=30"):
        assert env in DOCKERFILE, env
    assert "API_KEY=" not in DOCKERFILE  # secrets come from the runtime, never baked into the image
    # Chowning the installed venv would copy it into a second layer and double the image size.
    assert "chown -R appuser:appuser /app" not in DOCKERFILE
    for source in ("COPY --chown=appuser:appuser label ./label",
                   "COPY --chown=appuser:appuser train ./train",
                   "COPY --chown=appuser:appuser serve ./serve",
                   "COPY --chown=appuser:appuser monitor ./monitor",
                   "COPY --chown=appuser:appuser eval ./eval",
                   "COPY --chown=appuser:appuser web ./web",
                   "COPY --chown=appuser:appuser data/gold ./data/gold"):
        assert source in DOCKERFILE, source


def test_dockerfile_healthcheck_uses_readiness_not_liveness():
    healthcheck = DOCKERFILE.split("HEALTHCHECK", 1)[1]
    assert "http://127.0.0.1:8000/ready" in healthcheck
    assert "/health" not in healthcheck


def test_compose_is_locked_down_and_wired():
    assert '"127.0.0.1:8000:8000"' in COMPOSE
    assert "0.0.0.0" not in COMPOSE
    for needle in (
        "read_only: true",
        "no-new-privileges:true",
        "- ALL",
        "- /tmp",
        "restart: unless-stopped",
        "API_KEY: ${API_KEY:?",
        "DEMO_MODE: ${DEMO_MODE:-0}",
        "REQUEST_LOG: /data/logs/requests.jsonl",
        "DOCS_ENABLED: ${DOCS_ENABLED:-0}",
        "EAGER_LOAD: ${EAGER_LOAD:-1}",
        "./data/logs:/data/logs",
    ):
        assert needle in COMPOSE, needle
    # The host model directory must be mounted exactly where the container expects MODEL_DIR.
    assert "MODEL_DIR: /models/merged" in COMPOSE
    # Key rotation: passed through only when set, because the app rejects a blank API_KEYS.
    assert re.search(r"^\s*API_KEYS:\s*$", COMPOSE, re.M)


def test_compose_forwards_every_app_setting():
    env_names = set(re.findall(r'(?:os\.environ\.get|_int_env|_float_env|_bool_env)\(\s*"([A-Z0-9_]+)"', APP))
    # A container is not a personal install: LOCAL_MODE must stay off there.
    assert "LOCAL_MODE" in env_names and "LOCAL_MODE" not in COMPOSE and "LOCAL_MODE" not in DOCKERFILE
    for name in sorted(env_names - {"LOCAL_MODE"}):
        assert re.search(rf"^\s*{name}:", COMPOSE, re.M), f"compose.yaml ignores {name}"


def test_compose_mounts_the_model_read_only():
    assert re.search(r"^\s*-\s*\$\{MODEL_PATH:-[^}]+\}:/models/merged:ro\s*$", COMPOSE, re.M)


def test_env_example_documents_every_setting_and_has_no_default_secret():
    env_names = set(
        re.findall(r'(?:os\.environ\.get|_int_env|_float_env|_bool_env)\(\s*"([A-Z0-9_]+)"', APP)
    )
    assert {
        "API_KEY", "API_KEYS", "CORS_ORIGINS", "DEMO_MODE", "DOCS_ENABLED", "EAGER_LOAD", "INT8",
        "LOG_MAX_BYTES", "MAX_BODY_BYTES", "MAX_INPUT_CHARS", "MAX_QUEUE", "MODEL_DIR", "QUEUE_TIMEOUT_SECONDS",
        "RATE_LIMIT_PER_MIN", "REQUEST_LOG", "TRUST_REQUEST_ID_HEADER",
    } <= env_names
    for name in sorted(env_names):
        assert re.search(rf"^(?:#\s*)?{name}=", ENV_EXAMPLE, re.M), name
    # Compose-only host path variable is documented too.
    assert re.search(r"^MODEL_PATH=", ENV_EXAMPLE, re.M)
    # Fail closed: an unset key makes compose refuse to start instead of using a public default.
    assert re.search(r"^API_KEY=\s*$", ENV_EXAMPLE, re.M)
    assert "change-me" not in ENV_EXAMPLE
    assert "API_KEY=change" not in ENV_EXAMPLE


def test_ignore_files_protect_secrets_and_keep_runtime_files_in_build_context():
    gitignore = _ignore_lines(GITIGNORE)
    assert {".env", ".env.*", "!.env.example", ".venv/", "data/logs/", "models/"} <= gitignore

    dockerignore = _ignore_lines(DOCKERIGNORE)
    assert {".env", ".env.*", "!.env.example", "models", "data/logs", "extension", "tests",
            "scripts", "docs"} <= dockerignore

    copy_sources = []
    for line in DOCKERFILE.splitlines():
        match = re.match(r"^COPY\s+(?:--chown=appuser:appuser\s+)?(?!\-\-from)(\S+)\s+(\S+)$", line.strip())
        if match:
            copy_sources.append(match.group(1))
    assert copy_sources
    for source in copy_sources:
        assert source not in dockerignore, f"Dockerfile COPY source {source} is excluded by .dockerignore"
    assert "data/gold" in copy_sources


def test_ci_runs_lint_tests_and_a_docker_build_smoke_job():
    assert "uv sync --frozen --group dev --group ml" in CI
    assert "uvx ruff check label train serve monitor eval tests scripts" in CI
    assert "uv run pytest -v" in CI
    docker_job = CI.split("  docker:", 1)[1]
    assert "needs: lint-and-test" in docker_job
    assert "docker compose config -q" in docker_job
    assert "docker build -t complaint-extraction:ci ." in docker_job
    assert "scripts/smoke_test.py" in docker_job
    assert "--wait 60" in docker_job and "--expect-docs-disabled" in docker_job
    assert "-e DEMO_MODE=1" in docker_job and "-e API_KEY=" in docker_job


def test_smoke_script_is_stdlib_only_and_exposes_cli():
    tree = ast.parse(SMOKE)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "argparse", "json", "sys", "time", "urllib"}, imported
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "main" in functions
    methods = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert {"run", "wait_ready", "post_extract", "check", "check_security_headers"} <= methods
    assert "--api-key" in SMOKE and "--base-url" in SMOKE and "--expect-docs-disabled" in SMOKE


def test_makefile_exposes_dev_smoke_and_docker_targets():
    phony = next(line for line in MAKEFILE.splitlines() if line.startswith(".PHONY:"))
    for target in ("test", "lint", "run-demo", "smoke", "docker-build", "docker-config", "docker-up"):
        assert target in phony.split(), target
    assert re.search(r"^lint:\n\t.*scripts", MAKEFILE, re.M)
    assert re.search(r"^smoke:\n\t.*scripts/smoke_test\.py.*--base-url.*--api-key", MAKEFILE, re.M)
    assert re.search(r"^test:\n\t.*pytest", MAKEFILE, re.M)


def test_readme_and_production_docs_link_deployment_assets():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    production = (ROOT / "docs" / "PRODUCTION.md").read_text(encoding="utf-8")
    assert "docs/PRODUCTION.md" in readme
    assert "extension/README.md" in readme
    assert "scripts/smoke_test.py" in production
    assert "MODEL_PATH" in production and "smoke_test.py" in production
    assert "docker compose" in readme.lower()
