"""Production-readiness tests: hardening, web UI, extension manifest, demo mode, logging."""

import json
import re
import sys
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from serve.app import RateLimiter, _bool_env, _parse_cors_origins, create_app  # noqa: E402

GOOD = {
    "product_group": "credit_card",
    "issue": "fees_interest",
    "company": "Citi",
    "amount_in_dispute": 35.0,
    "contacted_company_first": True,
    "requested_resolution": "refund",
}


class Fake:
    name = "fake"

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def extract(self, text):
        self.calls += 1
        label = self.answers.pop(0) if self.answers else GOOD
        return label, ([] if label else ["invalid JSON"]), "raw", 0.01


def make_client(tmp_path, *args, **kwargs):
    return TestClient(create_app(*args, log_path=tmp_path / "requests.jsonl", **kwargs))


# --------------------------------------------------------------------------- web UI


def test_web_ui_served_at_root_with_security_headers(tmp_path):
    client = make_client(tmp_path, Fake([GOOD]))

    root = client.get("/")
    assert root.status_code == 200
    assert root.headers["content-type"].startswith("text/html")
    assert root.headers["x-content-type-options"] == "nosniff"
    assert root.headers["x-frame-options"] == "DENY"
    assert root.headers["referrer-policy"] == "no-referrer"
    assert root.headers["cache-control"] == "no-store"
    assert root.headers["x-request-id"]
    csp = root.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "Complaint Extractor" in root.text

    for asset, content_type in (
        ("/app.js", "javascript"),
        ("/styles.css", "text/css"),
        ("/favicon.svg", "image/svg+xml"),
    ):
        response = client.get(asset)
        assert response.status_code == 200, asset
        assert content_type in response.headers["content-type"]
        assert response.headers["x-request-id"]

    missing = client.get("/does-not-exist.txt")
    assert missing.status_code == 404
    assert missing.headers["x-request-id"]


def test_web_ui_has_no_inline_code_or_remote_assets():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    # CSP-safe: external script/stylesheet only, no inline handlers, styles or remote CDNs.
    assert '<script src="/app.js" defer></script>' in html
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html)
    assert "style=" not in html
    assert not re.search(r"\son[a-z]+\s*=", html)
    assert "innerHTML" not in js and "eval(" not in js and "document.write" not in js
    assert "http://" not in html and "https://" not in html
    assert "http://" not in css and "https://" not in css
    assert "@import" not in css


def test_web_ui_js_only_references_existing_element_ids():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    referenced = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    declared = set(re.findall(r'id="([^"]+)"', html))
    assert referenced
    assert referenced <= declared, sorted(referenced - declared)


def local_client(tmp_path, *, client=("127.0.0.1", 5000), base_url="http://127.0.0.1:8000", **kwargs):
    app = create_app(Fake([GOOD]), tmp_path / "l.jsonl", **kwargs)
    return TestClient(app, base_url=base_url, client=client)


def test_runs_locally_is_reported_only_when_true(tmp_path):
    def reported(client, **headers):
        return client.get("/api/v1/schema", headers=headers).json()["runs_locally"]

    assert reported(local_client(tmp_path, local_mode=True)) is True
    assert reported(local_client(tmp_path, local_mode=True, base_url="http://localhost:8000")) is True
    assert reported(local_client(tmp_path)) is False  # hosted or Docker
    assert reported(local_client(tmp_path, local_mode=True, client=("192.168.1.9", 5000))) is False
    assert reported(local_client(tmp_path, local_mode=True), **{"X-Forwarded-For": "203.0.113.5"}) is False


def test_local_mode_rejects_other_host_names(tmp_path):
    """A hostile site pointing its own domain at 127.0.0.1 must not reach the keyless API."""
    hostile = local_client(tmp_path, local_mode=True, base_url="http://evil.example:8000")
    response = hostile.post("/extract", json={"narrative": "x"})
    assert response.status_code == 400 and response.headers["x-frame-options"] == "DENY"
    assert local_client(tmp_path, base_url="http://app.example").get("/health").status_code == 200


def test_local_and_demo_notes_start_hidden_and_follow_the_server():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    for note in ("local-note", "demo-note"):
        assert re.search(rf'<p id="{note}"[^>]*\shidden>', html), note
    assert "schema.runs_locally === true" in js and "schema.demo_mode !== true" in js


# --------------------------------------------------------------------------- API surface


def test_versioned_extract_alias_and_schema_endpoint(tmp_path):
    client = make_client(tmp_path, Fake([GOOD, GOOD]))

    response = client.post("/api/v1/extract", json={"narrative": "charged a fee"})
    assert response.status_code == 200
    assert response.json()["valid"] is True
    assert response.headers["x-request-id"] == response.json()["request_id"]
    assert client.post("/extract", json={"narrative": "charged a fee"}).status_code == 200

    schema = client.get("/api/v1/schema")
    assert schema.status_code == 200
    body = schema.json()
    assert body["fields"][0] == "product_group"
    assert "credit_card" in body["product_groups"]
    assert "fees_interest" in body["issues"]
    assert "refund" in body["resolutions"]
    assert body["max_input_chars"] == 20_000
    assert body["api_key_required"] is False
    assert body["model"] == "fake"
    assert "fake" in body["model"]


def test_schema_endpoint_does_not_leak_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEY", "super-secret-value")
    client = make_client(tmp_path, Fake([GOOD]))
    body = client.get("/api/v1/schema").text
    assert "super-secret-value" not in body
    assert client.get("/api/v1/schema").json()["api_key_required"] is True


def test_docs_disabled_by_default_and_opt_in(tmp_path):
    default_client = make_client(tmp_path, Fake([GOOD]))
    assert default_client.get("/docs").status_code == 404
    assert default_client.get("/openapi.json").status_code == 404

    docs_client = make_client(tmp_path, Fake([GOOD]), docs_enabled=True)
    docs = docs_client.get("/docs")
    assert docs.status_code == 200
    assert "cdn.jsdelivr.net" in docs.headers["content-security-policy"]
    openapi = docs_client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    assert "/extract" in paths and "/api/v1/extract" in paths and "/api/v1/schema" in paths


def test_security_headers_present_on_http_errors(tmp_path):
    client = make_client(tmp_path, Fake([GOOD]), api_key="secret")
    unauthorized = client.post("/extract", json={"narrative": "x"})
    assert unauthorized.status_code == 401
    assert unauthorized.headers["x-request-id"]
    assert unauthorized.headers["x-content-type-options"] == "nosniff"
    assert unauthorized.headers["content-security-policy"].startswith("default-src 'self'")

    invalid = client.post("/extract", json={"narrative": " "}, headers={"X-API-Key": "secret"})
    assert invalid.status_code == 422
    assert invalid.headers["x-request-id"]
    assert invalid.headers["cache-control"] == "no-store"


# --------------------------------------------------------------------------- CORS


def test_cors_allow_list_controls_browser_origins(tmp_path):
    allowed = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
    client = make_client(
        tmp_path, Fake([GOOD]), cors_origins=[allowed, "https://app.example.com/"]
    )

    preflight = client.options(
        "/api/v1/extract",
        headers={
            "Origin": allowed,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-api-key",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == allowed
    assert "x-api-key" in preflight.headers["access-control-allow-headers"].lower()
    assert preflight.headers.get("access-control-allow-credentials") != "true"

    response = client.post("/extract", json={"narrative": "x"}, headers={"Origin": "https://app.example.com"})
    assert response.headers["access-control-allow-origin"] == "https://app.example.com"

    denied = client.post("/extract", json={"narrative": "x"}, headers={"Origin": "https://evil.example"})
    assert denied.status_code == 200
    assert "access-control-allow-origin" not in denied.headers


def test_cors_disabled_by_default(tmp_path):
    client = make_client(tmp_path, Fake([GOOD]))
    response = client.post("/extract", json={"narrative": "x"}, headers={"Origin": "https://app.example.com"})
    assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize(
    "origin",
    ["*", "ftp://example.com", "https://example.com/path", "https://user:pass@example.com"],
)
def test_cors_rejects_wildcard_and_malformed_origins(origin):
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        _parse_cors_origins(origin)


def test_cors_env_wildcard_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        create_app(log_path=tmp_path / "req.jsonl")


def test_cors_parses_and_deduplicates_origins():
    assert _parse_cors_origins(" https://app.example.com/ , chrome-extension://abc , https://app.example.com") == [
        "https://app.example.com",
        "chrome-extension://abc",
    ]


# --------------------------------------------------------------------------- auth


def test_multiple_api_keys_support_rotation(tmp_path):
    client = make_client(tmp_path, Fake([GOOD, GOOD, GOOD]), api_keys=["new-key", "old-key"])
    assert client.post("/extract", json={"narrative": "x"}, headers={"X-API-Key": "new-key"}).status_code == 200
    assert client.post("/extract", json={"narrative": "x"}, headers={"X-API-Key": "old-key"}).status_code == 200
    assert client.post("/extract", json={"narrative": "x"}, headers={"X-API-Key": "other"}).status_code == 401


def test_api_keys_env_and_conflicts(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEYS", "key-a, key-b")
    client = make_client(tmp_path, Fake([GOOD]))
    assert client.post("/extract", json={"narrative": "x"}, headers={"X-API-Key": "key-b"}).status_code == 200

    with pytest.raises(ValueError, match="API_KEYS"):
        make_client(tmp_path, Fake([GOOD]), api_keys=[" "])
    with pytest.raises(ValueError, match="not both"):
        make_client(tmp_path, Fake([GOOD]), api_key="a", api_keys=["b"])


def test_blank_api_keys_env_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEYS", " , ")
    with pytest.raises(ValueError, match="API_KEYS"):
        create_app(log_path=tmp_path / "req.jsonl")


# --------------------------------------------------------------------------- body limits


def test_content_length_over_limit_returns_413(tmp_path):
    client = make_client(tmp_path, Fake([GOOD]), max_body_bytes=200)
    response = client.post("/extract", json={"narrative": "a" * 300})
    assert response.status_code == 413
    assert "exceeds max size" in response.json()["detail"]
    assert response.headers["x-request-id"]
    assert response.headers["x-content-type-options"] == "nosniff"


def test_chunked_body_without_content_length_is_still_limited(tmp_path):
    client = make_client(tmp_path, Fake([GOOD]), max_body_bytes=200)

    def body():
        yield b'{"narrative": "'
        yield b"a" * 500
        yield b'"}'

    response = client.post("/extract", content=body(), headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    assert response.headers["x-request-id"]


def test_body_limit_configuration_is_validated(tmp_path):
    with pytest.raises(ValueError, match="MAX_BODY_BYTES"):
        make_client(tmp_path, Fake([GOOD]), max_body_bytes=10)
    with pytest.raises(ValueError, match="MAX_BODY_BYTES"):
        make_client(tmp_path, Fake([GOOD]), max_body_bytes=10_000_001)


# --------------------------------------------------------------------------- logging


def test_request_log_rotates_at_size_cap(tmp_path):
    log = tmp_path / "requests.jsonl"
    client = make_client(tmp_path, Fake([GOOD, GOOD]), log_max_bytes=300)

    for _ in range(2):
        assert client.post("/extract", json={"narrative": "charged a fee"}).status_code == 200

    rotated = tmp_path / "requests.jsonl.1"
    assert rotated.is_file() and log.is_file()
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1
    assert len(rotated.read_text(encoding="utf-8").splitlines()) == 1
    record = json.loads(log.read_text(encoding="utf-8"))
    assert record["label"] == GOOD and record["valid"] is True


def test_request_log_never_contains_the_narrative(tmp_path):
    log = tmp_path / "requests.jsonl"
    client = make_client(tmp_path, Fake([GOOD]))
    secret_narrative = "my account 1234567890 was charged"
    client.post("/extract", json={"narrative": secret_narrative})
    text = log.read_text(encoding="utf-8")
    assert secret_narrative not in text and "1234567890" not in text
    record = json.loads(text)
    assert record["input_words"] == 5


# --------------------------------------------------------------------------- rate limiter


def test_rate_limiter_evicts_stale_clients(tmp_path, monkeypatch):
    monkeypatch.setattr(RateLimiter, "_EVICT_EVERY", 2)
    limiter = RateLimiter(5, window_seconds=0.01)
    assert limiter.allow("a")[0] is True
    time.sleep(0.02)
    assert limiter.allow("b")[0] is True  # second call triggers eviction of stale "a"
    assert limiter.tracked_clients() == 1

    limited = RateLimiter(1)
    assert limited.allow("ip")[0] is True
    allowed, retry_after = limited.allow("ip")
    assert allowed is False and retry_after >= 1


# --------------------------------------------------------------------------- demo mode


def test_demo_mode_serves_rule_based_labels(tmp_path):
    client = make_client(tmp_path, demo_mode=True)
    assert client.get("/ready").status_code == 200
    assert "rules-demo" in client.get("/health").json()["model"]

    response = client.post(
        "/extract",
        json={"narrative": "I was charged an unexpected $350 interest fee by Citi and want a refund."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["label"]["company"] == "Citi"
    assert body["label"]["issue"] == "fees_interest"
    assert body["label"]["requested_resolution"] == "refund"


def test_demo_mode_env_and_bool_parsing(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    client = make_client(tmp_path)
    assert client.get("/ready").status_code == 200

    monkeypatch.setenv("DEMO_MODE", "maybe")
    with pytest.raises(ValueError, match="DEMO_MODE"):
        _bool_env("DEMO_MODE", False)
    with pytest.raises(ValueError, match="DEMO_MODE"):
        make_client(tmp_path)


# --------------------------------------------------------------------------- startup / readiness


class _StartupStudent:
    def __init__(self, path, int8=False):
        self.name = f"startup:{Path(path).name}"

    def extract(self, _text):
        return GOOD, [], "raw", 0.01


def test_eager_load_makes_service_ready_at_startup(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setitem(sys.modules, "predict", types.SimpleNamespace(Student=_StartupStudent))

    app = create_app(log_path=tmp_path / "req.jsonl")
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        assert client.get("/health").json() == {"status": "ok", "model": "startup:model"}


def test_eager_load_can_be_disabled(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setitem(sys.modules, "predict", types.SimpleNamespace(Student=_StartupStudent))

    app = create_app(log_path=tmp_path / "req.jsonl", eager_load=False)
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 503
        assert client.post("/extract", json={"narrative": "x"}).status_code == 200
        assert client.get("/ready").status_code == 200


# --------------------------------------------------------------------------- browser extension


def test_extension_manifest_is_minimal_mv3():
    ext = ROOT / "extension"
    manifest = json.loads((ext / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert manifest["permissions"] == ["storage"]
    assert "content_scripts" not in manifest
    assert sorted(manifest["host_permissions"]) == ["http://127.0.0.1/*", "http://localhost/*"]
    assert manifest["optional_host_permissions"] == ["http://*/*", "https://*/*"]
    assert manifest["action"]["default_popup"] == "popup.html"
    for rel in list(manifest["icons"].values()) + list(manifest["action"]["default_icon"].values()):
        path = ext / rel
        assert path.is_file(), rel
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_extension_popup_is_csp_safe_and_ids_match():
    ext = ROOT / "extension"
    html = (ext / "popup.html").read_text(encoding="utf-8")
    js = (ext / "popup.js").read_text(encoding="utf-8")
    css = (ext / "popup.css").read_text(encoding="utf-8")

    assert '<script src="popup.js" defer></script>' in html
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html)
    assert "style=" not in html
    assert not re.search(r"\son[a-z]+\s*=", html)
    assert "innerHTML" not in js and "eval(" not in js
    assert "http://" not in css and "https://" not in css
    assert not re.search(r'(?:src|href)="https?://', html)
    assert "https://" not in html

    referenced = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    declared = set(re.findall(r'id="([^"]+)"', html))
    assert referenced
    assert referenced <= declared, sorted(referenced - declared)

    # Host permission requests must be derived from the validated URL origin, never wildcards.
    assert "chrome.permissions.request" in js
    assert "https://*/*" not in js and "http://*/*" not in js
    assert 'rel="stylesheet" href="popup.css"' in html
    assert (ext / "README.md").is_file()
