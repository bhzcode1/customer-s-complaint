"""Edge-case and adversarial backend tests for the extraction service."""

import inspect
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from serve.app import RateLimiter, create_app  # noqa: E402

GOOD = {
    "product_group": "credit_card",
    "issue": "fees_interest",
    "company": "Citi",
    "amount_in_dispute": 35.0,
    "contacted_company_first": True,
    "requested_resolution": "refund",
}
JSON_HEADERS = {"Content-Type": "application/json"}


class Fake:
    name = "fake"

    def __init__(self, answer=GOOD, notes=None):
        self.answer = answer
        self.notes = [] if notes is None else notes
        self.texts = []

    def extract(self, text):
        self.texts.append(text)
        return self.answer, self.notes, "raw", 0.01


def make_client(tmp_path, extractor=None, **kwargs):
    extractor = Fake() if extractor is None else extractor
    return TestClient(
        create_app(extractor, log_path=tmp_path / "requests.jsonl", **kwargs),
        raise_server_exceptions=False,
    )


# --------------------------------------------------------------------------- input validation


def test_length_limit_is_consistent_413_at_the_cap_boundary(tmp_path):
    client = make_client(tmp_path)
    assert client.post("/extract", json={"narrative": "a" * 20_000}).status_code == 200
    over = client.post("/extract", json={"narrative": "a" * 20_001})
    assert over.status_code == 413
    assert "20000" in over.json()["detail"]
    assert over.headers["x-request-id"]

    custom = make_client(tmp_path, max_input_chars=10)
    response = custom.post("/extract", json={"narrative": "a" * 11})
    assert response.status_code == 413
    assert "10 chars" in response.json()["detail"]


def test_unicode_escaped_bodies_within_default_cap_are_accepted(tmp_path):
    client = make_client(tmp_path)
    # Worst case for the body cap: 20,000 astral chars JSON-escaped to surrogate pairs.
    escaped = json.dumps({"narrative": "😀" * 20_000}).encode("ascii")
    assert len(escaped) > 200_000
    assert client.post("/extract", content=escaped, headers=JSON_HEADERS).status_code == 200
    utf8 = json.dumps({"narrative": "é" * 20_000}, ensure_ascii=False).encode("utf-8")
    assert client.post("/extract", content=utf8, headers=JSON_HEADERS).status_code == 200
    too_long = json.dumps({"narrative": "😀" * 20_001}).encode("ascii")
    assert client.post("/extract", content=too_long, headers=JSON_HEADERS).status_code == 413


def test_narrative_is_stripped_before_reaching_the_model(tmp_path):
    fake = Fake()
    client = make_client(tmp_path, fake)
    assert client.post("/extract", json={"narrative": "  line one\nline two\t \n"}).status_code == 200
    assert fake.texts == ["line one\nline two"]


def test_validation_errors_are_compact_safe_and_do_not_echo_input(tmp_path):
    client = make_client(tmp_path)
    sentinel = "SENTINEL-" + "x" * 100
    wrong_type = client.post("/extract", json={"narrative": 123, "complaint_id": sentinel})
    assert wrong_type.status_code == 422
    body = wrong_type.json()
    assert body["request_id"] == wrong_type.headers["x-request-id"]
    assert body["detail"][0]["loc"] == "narrative"
    assert set(body["detail"][0]) == {"loc", "msg", "type"}
    assert sentinel not in wrong_type.text  # raw inputs are not reflected back

    for payload in ({"narrative": ""}, {"narrative": "   "}, {}, {"narrative": None}, {"narrative": True}):
        assert client.post("/extract", json=payload).status_code == 422
    assert client.post("/extract", content=b"{", headers=JSON_HEADERS).status_code == 422
    assert client.post("/extract", content=b"null", headers=JSON_HEADERS).status_code == 422
    deep = client.post("/extract", content=b"[" * 5000 + b"]" * 5000, headers=JSON_HEADERS)
    assert deep.status_code in {400, 422}


def test_extra_fields_are_rejected(tmp_path):
    client = make_client(tmp_path)
    response = client.post("/extract", json={"narrative": "valid text", "typo": 1})
    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["loc"] == "typo" and error["type"] == "extra_forbidden"


def test_lone_surrogates_and_control_characters_return_422_not_500(tmp_path):
    client = make_client(tmp_path)
    surrogate = client.post("/extract", content=b'{"narrative":"\\ud800"}', headers=JSON_HEADERS)
    assert surrogate.status_code == 422
    assert surrogate.json()["detail"][0]["loc"] == "narrative"
    assert surrogate.headers["x-request-id"]

    nul = client.post("/extract", json={"narrative": "bad\x00text"})
    assert nul.status_code == 422
    assert "control characters" in nul.json()["detail"][0]["msg"]

    newline_and_tab = client.post("/extract", json={"narrative": "line1\nline2\tend"})
    assert newline_and_tab.status_code == 200


def test_metadata_field_bounds(tmp_path):
    client = make_client(tmp_path)
    base = {"narrative": "text"}
    assert client.post("/extract", json={**base, "complaint_id": "c" * 128, "received": "r" * 32}).status_code == 200
    assert client.post("/extract", json={**base, "complaint_id": "c" * 129}).status_code == 422
    assert client.post("/extract", json={**base, "received": "r" * 33}).status_code == 422


# --------------------------------------------------------------------------- media types and methods


def test_extract_requires_json_content_type_and_no_content_encoding(tmp_path):
    client = make_client(tmp_path)
    body = b'{"narrative": "hello"}'
    assert client.post("/extract", content=body, headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post("/extract", content=body).status_code == 415
    assert client.post(
        "/extract", content=body, headers={"Content-Type": "application/json; charset=utf-8"}
    ).status_code == 200
    assert client.post(
        "/extract", content=body, headers={"Content-Type": "application/vnd.api+json"}
    ).status_code == 200
    compressed = client.post(
        "/extract", content=body, headers={**JSON_HEADERS, "Content-Encoding": "gzip"}
    )
    assert compressed.status_code == 415
    assert "Content-Encoding" in compressed.json()["detail"]
    identity = client.post(
        "/extract", content=body, headers={**JSON_HEADERS, "Content-Encoding": "identity"}
    )
    assert identity.status_code == 200


def test_wrong_methods_on_extract_return_405_with_allow_header(tmp_path):
    client = make_client(tmp_path)
    for path in ("/extract", "/api/v1/extract"):
        for method in ("get", "put", "patch", "delete", "options", "head"):
            response = getattr(client, method)(path)
            assert response.status_code == 405, (path, method, response.status_code)
            assert response.headers["allow"] == "POST"
    health = client.post("/health")
    assert health.status_code == 405
    assert "GET" in health.headers["allow"]


def test_static_assets_reject_traversal_and_missing_paths(tmp_path):
    client = make_client(tmp_path)
    for probe in ("/%2e%2e%2fserve%2fapp.py", "/..%2fserve/app.py", "/%2e%2e/%2e%2e/etc/passwd"):
        response = client.get(probe)
        assert response.status_code in {400, 404}
        assert "create_app" not in response.text and "root:" not in response.text
    assert client.get("/index.html").status_code == 200
    assert client.get("/icons/").status_code == 404
    head = client.head("/")
    assert head.status_code == 200
    assert head.headers["x-content-type-options"] == "nosniff"


# --------------------------------------------------------------------------- model output guards


def test_non_finite_model_amounts_are_rejected_safely(tmp_path):
    for amount in (float("inf"), float("-inf"), float("nan")):
        answer = {**GOOD, "amount_in_dispute": amount}
        client = make_client(tmp_path, Fake(answer))
        response = client.post("/extract", json={"narrative": "x"})
        assert response.status_code == 200
        body = response.json()
        assert body["valid"] is False and body["label"] is None
        assert any("amount_in_dispute" in note for note in body["notes"])


def test_malformed_model_labels_and_notes_are_normalised(tmp_path):
    client = make_client(tmp_path, Fake(["not-an-object"], notes="oops"))
    body = client.post("/extract", json={"narrative": "x"}).json()
    assert body["valid"] is False and body["label"] is None
    assert isinstance(body["notes"], list) and body["notes"][0] == "oops"
    assert any("not a JSON object" in note for note in body["notes"])

    extra_key = make_client(tmp_path, Fake({**GOOD, "unexpected": 1}))
    body = extra_key.post("/extract", json={"narrative": "x"}).json()
    assert body["valid"] is False and any("unexpected" in note for note in body["notes"])


def test_retry_succeeds_and_records_attempts(tmp_path):
    class Flaky:
        name = "flaky"

        def __init__(self):
            self.calls = 0

        def extract(self, _text):
            self.calls += 1
            return (None, ["invalid JSON"], "raw", 0.01) if self.calls == 1 else (GOOD, [], "raw", 0.01)

    log = tmp_path / "requests.jsonl"
    client = TestClient(create_app(Flaky(), log_path=log))
    response = client.post("/extract", json={"narrative": "x"})
    assert response.status_code == 200 and response.json()["valid"] is True
    record = json.loads(log.read_text(encoding="utf-8"))
    assert record["attempts"] == 2 and "queue_ms" in record and record["queue_ms"] >= 0


# --------------------------------------------------------------------------- queueing and concurrency


def test_queue_timeout_returns_503_when_model_is_busy(tmp_path):
    started = threading.Event()
    release = threading.Event()

    class Slow:
        name = "slow"

        def extract(self, _text):
            started.set()
            release.wait(3)
            return GOOD, [], "raw", 0.01

    client = make_client(tmp_path, Slow(), queue_timeout_seconds=0.05)
    first = {}

    def run_first():
        first["response"] = client.post("/extract", json={"narrative": "first"})

    thread = threading.Thread(target=run_first)
    thread.start()
    try:
        assert started.wait(2)
        busy = client.post("/extract", json={"narrative": "second"})
        assert busy.status_code == 503
        assert busy.json()["detail"] == "service busy, try again shortly"
        assert busy.headers["retry-after"] == "1"
        assert busy.headers["x-request-id"]
    finally:
        release.set()
        thread.join(timeout=5)
    assert first["response"].status_code == 200
    assert first["response"].json()["valid"] is True


def test_queue_timeout_configuration_is_validated(tmp_path, monkeypatch):
    for bad in ("-1", "abc", "nan", "inf"):
        monkeypatch.setenv("QUEUE_TIMEOUT_SECONDS", bad)
        with pytest.raises(ValueError, match="QUEUE_TIMEOUT_SECONDS"):
            create_app(Fake(), log_path=tmp_path / "req.jsonl")
    monkeypatch.setenv("QUEUE_TIMEOUT_SECONDS", "0")
    client = make_client(tmp_path)
    assert client.post("/extract", json={"narrative": "x"}).status_code == 200
    with pytest.raises(ValueError, match="QUEUE_TIMEOUT_SECONDS"):
        create_app(Fake(), log_path=tmp_path / "req.jsonl", queue_timeout_seconds=-1)
    with pytest.raises(ValueError, match="QUEUE_TIMEOUT_SECONDS"):
        create_app(Fake(), log_path=tmp_path / "req.jsonl", queue_timeout_seconds=float("nan"))


def test_concurrent_requests_all_succeed_and_log_lines_stay_valid(tmp_path):
    log = tmp_path / "requests.jsonl"
    client = TestClient(create_app(Fake(), log_path=log))
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(lambda i: client.post("/extract", json={"narrative": f"text {i}"}), range(16)))
    assert all(r.status_code == 200 and r.json()["valid"] for r in responses)
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 16
    assert len({r["request_id"] for r in records}) == 16


def test_rate_limiter_is_thread_safe():
    limiter = RateLimiter(10)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _i: limiter.allow("client")[0], range(40)))
    assert sum(results) == 10
    assert limiter.allow("other-client")[0] is True


def test_failed_auth_is_limited_without_locking_out_valid_keys(tmp_path):
    client = make_client(tmp_path, api_key="secret", rate_limit_per_min=2)

    def post(key):
        return client.post("/extract", json={"narrative": "x"}, headers={"X-API-Key": key})

    assert [post("wrong").status_code for _ in range(3)] == [401, 401, 429]
    assert "Retry-After" in post("wrong").headers
    # Same IP (e.g. everyone behind one proxy): the valid key keeps its full, separate budget.
    assert [post("secret").status_code for _ in range(3)] == [200, 200, 429]


class Blocking:
    """Holds the model lock until released."""

    name = "blocking"

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def extract(self, _text):
        self.started.set()
        self.release.wait(10)
        return GOOD, [], "raw", 0.01


def test_full_queue_rejects_immediately_and_recovers(tmp_path):
    model = Blocking()
    client = make_client(tmp_path, model, max_queue=1, queue_timeout_seconds=10)

    def post(_i=0):
        return client.post("/extract", json={"narrative": "x"})

    with ThreadPoolExecutor(max_workers=6) as pool:
        try:
            running = pool.submit(post)
            assert model.started.wait(5)
            others = [pool.submit(post) for _ in range(5)]
            # One of the five waits; the other four must be rejected while the model is still busy.
            rejected = []
            for future in as_completed(others, timeout=5):
                rejected.append(future.result())
                if len(rejected) == 4:
                    break
            assert not model.release.is_set()
            assert [r.status_code for r in rejected] == [503] * 4
            assert all(r.headers["retry-after"] == "1" for r in rejected)
        finally:
            model.release.set()
        assert running.result().status_code == 200
        assert sorted(f.result().status_code for f in others) == [200] + [503] * 4
    # Every slot was returned, including after rejections.
    assert [post().status_code for _ in range(3)] == [200] * 3


def test_queue_slot_is_released_when_the_model_crashes(tmp_path):
    class Crashing:
        name = "crashing"

        def extract(self, _text):
            raise RuntimeError("boom")

    client = make_client(tmp_path, Crashing(), max_queue=0)
    assert [client.post("/extract", json={"narrative": "x"}).status_code for _ in range(3)] == [500] * 3


def test_probes_do_not_need_a_worker_thread(tmp_path):
    """Sync endpoints run in a 40-thread pool that waiting requests can exhaust; probes must not."""
    app = create_app(Fake(), log_path=tmp_path / "requests.jsonl")
    endpoints = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    for path in ("/health", "/ready", "/api/v1/schema"):
        assert inspect.iscoroutinefunction(endpoints[path]), path


def test_max_queue_configuration_is_validated(tmp_path, monkeypatch):
    for bad in ("-1", "33", "abc"):
        monkeypatch.setenv("MAX_QUEUE", bad)
        with pytest.raises(ValueError, match="MAX_QUEUE"):
            create_app(Fake(), log_path=tmp_path / "req.jsonl")
    monkeypatch.setenv("MAX_QUEUE", "0")
    client = make_client(tmp_path)
    assert client.get("/api/v1/schema").json()["max_queue"] == 0
    assert client.post("/extract", json={"narrative": "x"}).status_code == 200


# --------------------------------------------------------------------------- request ID / logging


def test_request_id_header_is_ignored_unless_trusted(tmp_path):
    client = make_client(tmp_path)
    response = client.post("/extract", json={"narrative": "x"}, headers={"X-Request-ID": "trace-12345678"})
    assert response.headers["x-request-id"] != "trace-12345678"
    assert len(response.headers["x-request-id"]) == 36

    trusted_log = tmp_path / "trusted.jsonl"
    trusted = TestClient(create_app(Fake(), log_path=trusted_log, trust_request_id_header=True))
    echoed = trusted.post("/extract", json={"narrative": "x"}, headers={"X-Request-ID": "trace-12345678"})
    assert echoed.headers["x-request-id"] == "trace-12345678"
    record = json.loads(trusted_log.read_text(encoding="utf-8"))
    assert record["request_id"] == "trace-12345678"

    for bad in ("short", "has space", "x" * 65, "bad!chars", "with/slash"):
        response = trusted.post("/extract", json={"narrative": "x"}, headers={"X-Request-ID": bad})
        assert response.headers["x-request-id"] != bad
        assert len(response.headers["x-request-id"]) == 36


def test_trust_request_id_env_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUST_REQUEST_ID_HEADER", "maybe")
    with pytest.raises(ValueError, match="TRUST_REQUEST_ID_HEADER"):
        create_app(Fake(), log_path=tmp_path / "req.jsonl")
    monkeypatch.setenv("TRUST_REQUEST_ID_HEADER", "1")
    client = TestClient(create_app(Fake(), log_path=tmp_path / "req.jsonl"))
    response = client.post("/extract", json={"narrative": "x"}, headers={"X-Request-ID": "proxy-id-12345"})
    assert response.headers["x-request-id"] == "proxy-id-12345"


def test_log_write_failure_does_not_fail_the_user_request(tmp_path, monkeypatch, caplog):
    import serve.app as app_module

    def broken_append(path, line, max_bytes):
        raise OSError("disk full")

    monkeypatch.setattr(app_module, "_append_log", broken_append)
    client = make_client(tmp_path)
    response = client.post("/extract", json={"narrative": "still works"})
    assert response.status_code == 200
    assert response.json()["valid"] is True
    assert "could not write request log" in caplog.text
    assert response.json()["request_id"] in caplog.text


def test_schema_endpoint_reports_effective_limits(tmp_path):
    client = make_client(
        tmp_path,
        max_input_chars=123,
        rate_limit_per_min=7,
        queue_timeout_seconds=2.5,
        max_body_bytes=4096,
    )
    body = client.get("/api/v1/schema").json()
    assert body["max_input_chars"] == 123
    assert body["requests_per_minute"] == 7
    assert body["queue_timeout_seconds"] == 2.5
    assert body["max_body_bytes"] == 4096
    assert body["version"] == "1.2.0"


def test_health_endpoints_are_public_even_with_api_key(tmp_path):
    client = make_client(tmp_path, api_key="secret")
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200
    assert client.get("/api/v1/schema").status_code == 200
    assert client.post("/extract", json={"narrative": "x"}).status_code == 401


def test_slow_requests_do_not_block_liveness_probe(tmp_path):
    started = threading.Event()
    release = threading.Event()

    class Slow:
        name = "slow"

        def extract(self, _text):
            started.set()
            release.wait(3)
            return GOOD, [], "raw", 0.01

    client = make_client(tmp_path, Slow(), queue_timeout_seconds=1)
    thread = threading.Thread(target=lambda: client.post("/extract", json={"narrative": "x"}))
    thread.start()
    try:
        assert started.wait(2)
        t0 = time.monotonic()
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        assert time.monotonic() - t0 < 1.0
    finally:
        release.set()
        thread.join(timeout=5)


# --------------------------------------------------------------------------- model output / encoding guards


def test_non_ascii_api_key_header_returns_401_not_500(tmp_path):
    client = make_client(tmp_path, api_key="secret")
    # Send raw bytes like a real HTTP client whose header was decoded as latin-1 by the server.
    response = client.post(
        "/extract",
        json={"narrative": "hello"},
        headers=[(b"X-API-Key", b"caf\xe9")],
    )
    assert response.status_code == 401
    assert response.json() == {"detail": "invalid or missing API key"}
    assert response.headers["x-request-id"]


def test_model_notes_are_normalised_bounded_and_json_safe(tmp_path):
    from serve.app import MAX_NOTE_CHARS, MAX_NOTES

    cases = [
        [object()],
        [float("nan")],
        ["\ud800"],
        {"x": 1},
        ["ok", object(), float("inf"), None, "\ud800"],
        ["a" * 600] + [f"note {i}" for i in range(30)],
    ]
    for notes in cases:
        log = tmp_path / "requests.jsonl"
        client = TestClient(create_app(Fake(notes=notes), log_path=log), raise_server_exceptions=False)
        response = client.post("/extract", json={"narrative": "hello"})
        assert response.status_code == 200, notes
        body = response.json()
        assert body["valid"] is True and isinstance(body["notes"], list)
        assert all(isinstance(note, str) for note in body["notes"])
        assert len(body["notes"]) <= MAX_NOTES + 1
        assert all(len(note) <= MAX_NOTE_CHARS + 1 for note in body["notes"])
        assert all(note.encode("utf-8") is not None for note in body["notes"])
        record = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        assert record["notes"] == body["notes"]
        # Response body itself must be valid UTF-8 JSON (no lone surrogates leaked through).
        json.loads(response.content.decode("utf-8"))


def test_label_with_lone_surrogate_is_rejected_safely(tmp_path):
    answer = {**GOOD, "company": "Ci\ud800ti"}
    client = make_client(tmp_path, Fake(answer))
    response = client.post("/extract", json={"narrative": "hello"})
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is False and body["label"] is None
    assert any("JSON-encodable" in note for note in body["notes"])
    json.loads(response.content.decode("utf-8"))


def test_unhandled_model_error_returns_safe_500_with_security_headers(tmp_path):
    class Exploding(Fake):
        def extract(self, _text):
            raise RuntimeError("secret internal path /etc/passwd and stack detail")

    client = make_client(tmp_path, Exploding())
    response = client.post("/extract", json={"narrative": "hello"})
    assert response.status_code == 500
    body = response.json()
    assert body["error"] == "internal server error"
    assert "secret internal path" not in response.text and "passwd" not in response.text
    assert body["request_id"] and body["request_id"] == response.headers["x-request-id"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["permissions-policy"] == "camera=(), microphone=(), geolocation=()"
    assert response.headers["cross-origin-opener-policy"] == "same-origin"
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["cache-control"] == "no-store"


# --------------------------------------------------------------------------- raw ASGI edge cases


def raw_asgi(app, method, path, headers=(), body=b"", more_body=False):
    """Drive the ASGI app directly so malformed headers (e.g. negative Content-Length) can be tested."""
    import asyncio

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (k.lower().encode("ascii") if isinstance(k, str) else k.lower(),
             v.encode("latin-1") if isinstance(v, str) else v)
            for k, v in headers
        ],
        "client": ("127.0.0.1", 45678),
        "server": ("127.0.0.1", 8000),
    }
    if more_body:
        messages = [
            {"type": "http.request", "body": body[:10], "more_body": True},
            {"type": "http.request", "body": body[10:], "more_body": False},
        ]
    else:
        messages = [{"type": "http.request", "body": body, "more_body": False}]
    sent = []

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    response_headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in start["headers"]}
    payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], response_headers, payload


def test_malformed_or_negative_content_length_is_rejected(tmp_path):
    app = create_app(Fake(), log_path=tmp_path / "req.jsonl", max_body_bytes=1024)
    for value in ("-1", "abc", "-999"):
        status, _headers, body = raw_asgi(
            app,
            "POST",
            "/extract",
            headers=[("content-type", "application/json"), ("content-length", value)],
            body=b'{"narrative":"hello"}',
        )
        assert status == 400, value
        assert json.loads(body) == {"detail": "invalid Content-Length header"}


def test_oversized_declared_and_chunked_bodies_return_413_and_close(tmp_path):
    app = create_app(Fake(), log_path=tmp_path / "req.jsonl", max_body_bytes=128)
    declared_status, declared_headers, declared_body = raw_asgi(
        app,
        "POST",
        "/extract",
        headers=[("content-type", "application/json"), ("content-length", "500")],
        body=b'{"narrative":"hello"}',
    )
    assert declared_status == 413
    assert "128" in json.loads(declared_body)["detail"]
    assert declared_headers.get("connection") == "close"

    chunked_status, chunked_headers, _body = raw_asgi(
        app,
        "POST",
        "/extract",
        headers=[("content-type", "application/json")],
        body=b'{"narrative":"' + b"a" * 500 + b'"}',
        more_body=True,
    )
    assert chunked_status == 413
    assert chunked_headers.get("connection") == "close"
    assert chunked_headers.get("x-content-type-options") == "nosniff"
    assert chunked_headers.get("x-request-id")


def test_cors_origin_configuration_rejects_malformed_origins(tmp_path):
    bad_origins = [
        "*",
        "http://exa mple.com",
        "http://example.com:notaport",
        "http://",
        "https://user@example.com",
        "https://user:pass@example.com",
        "ftp://example.com",
        "http://example.com/path",
        "http://example.com?x=1",
        "http://example.com#frag",
    ]
    for bad in bad_origins:
        with pytest.raises(ValueError):
            create_app(Fake(), log_path=tmp_path / "req.jsonl", cors_origins=[bad])
        with pytest.raises(ValueError):
            create_app(Fake(), log_path=tmp_path / "req.jsonl", cors_origins=[f"https://ok.example, {bad}"])


def test_cors_origin_configuration_accepts_extension_and_ipv6_origins(tmp_path):
    origins = [
        "chrome-extension://abcdefghijklmnopabcdefghijklmnop",
        "http://127.0.0.1:3000/",
        "http://[::1]:5173",
    ]
    client = make_client(
        tmp_path, cors_origins=origins, rate_limit_per_min=100, max_body_bytes=1024, max_input_chars=100
    )
    for origin in ("chrome-extension://abcdefghijklmnopabcdefghijklmnop", "http://127.0.0.1:3000", "http://[::1]:5173"):
        response = client.get("/api/v1/schema", headers={"Origin": origin})
        assert response.headers.get("access-control-allow-origin") == origin
    denied = client.get("/api/v1/schema", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in denied.headers
