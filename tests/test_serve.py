import json
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent))
from serve.app import create_app  # noqa: E402

GOOD = {"product_group": "credit_card", "issue": "fees_interest", "company": "Citi",
        "amount_in_dispute": 35.0, "contacted_company_first": True, "requested_resolution": "refund"}


class Fake:
    name = "fake"

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def extract(self, text):
        self.calls += 1
        label = self.answers.pop(0)
        return label, ([] if label else ["invalid JSON"]), "raw", 0.01


class Crashing:
    name = "crashing"

    def extract(self, text):
        raise RuntimeError("secret internal stack detail")


def test_extract_logs_request(tmp_path):
    log = tmp_path / "req.jsonl"
    client = TestClient(create_app(Fake([GOOD]), log))
    r = client.post("/extract", json={"narrative": "a b c", "complaint_id": "1", "received": "2026-01-02"})
    assert r.status_code == 200
    body = r.json()
    assert body["valid"] and body["label"] == GOOD and body["request_id"]
    assert r.headers["X-Request-ID"] == body["request_id"]
    rec = json.loads(log.read_text())
    assert rec["input_words"] == 3 and rec["received"] == "2026-01-02" and rec["attempts"] == 1
    assert client.get("/health").json() == {"status": "ok", "model": "fake"}
    assert client.get("/ready").json() == {"status": "ready", "loaded": True}


def test_ready_is_false_until_configured_model_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "model"))
    client = TestClient(create_app(log_path=tmp_path / "req.jsonl"))

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready", "loaded": False}


def test_failed_model_load_stays_not_ready(tmp_path, monkeypatch):
    class FailingStudent:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("model could not be loaded")

    monkeypatch.setitem(sys.modules, "predict", types.SimpleNamespace(Student=FailingStudent))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "model"))
    client = TestClient(create_app(log_path=tmp_path / "req.jsonl"), raise_server_exceptions=False)

    response = client.post("/extract", json={"narrative": "load failure"})

    assert response.status_code == 500
    assert client.get("/ready").status_code == 503
    assert client.get("/ready").json() == {"status": "not_ready", "loaded": False}


def test_invalid_output_retried_once_then_null(tmp_path):
    fake = Fake([None, None])
    r = TestClient(create_app(fake, tmp_path / "l.jsonl")).post("/extract", json={"narrative": "x"})
    body = r.json()
    assert body["label"] is None and body["valid"] is False and body["notes"] == ["invalid JSON"]
    assert fake.calls == 2


def test_retry_can_recover(tmp_path):
    r = TestClient(create_app(Fake([None, GOOD]), tmp_path / "l.jsonl")).post("/extract", json={"narrative": "x"})
    assert r.json()["valid"]


def test_schema_guard_rejects_partial_label(tmp_path):
    bad = {"product_group": "credit_card"}  # missing required fields
    r = TestClient(create_app(Fake([bad]), tmp_path / "l.jsonl")).post("/extract", json={"narrative": "x"})
    body = r.json()
    assert body["valid"] is False and body["label"] is None and body["notes"]


def test_input_validation_rejects_blank_and_oversized(tmp_path):
    client = TestClient(create_app(Fake([GOOD]), tmp_path / "l.jsonl", max_input_chars=10))
    assert client.post("/extract", json={"narrative": "   "}).status_code == 422
    assert client.post("/extract", json={"narrative": ""}).status_code == 422
    assert client.post("/extract", json={"narrative": "a" * 11}).status_code == 413


def test_api_key_auth_enforced_when_configured(tmp_path):
    client = TestClient(create_app(Fake([GOOD]), tmp_path / "l.jsonl", api_key="top-secret"))
    assert client.get("/health").status_code == 200  # liveness stays public
    assert client.post("/extract", json={"narrative": "x"}).status_code == 401
    assert client.post("/extract", json={"narrative": "x"}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/extract", json={"narrative": "x"}, headers={"X-API-Key": "top-secret"}).status_code == 200


def test_rate_limiter_returns_429(tmp_path):
    client = TestClient(create_app(Fake([GOOD, GOOD, GOOD]), tmp_path / "l.jsonl", rate_limit_per_min=2))
    assert client.post("/extract", json={"narrative": "one"}).status_code == 200
    assert client.post("/extract", json={"narrative": "two"}).status_code == 200
    r = client.post("/extract", json={"narrative": "three"})
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_unhandled_error_returns_safe_json(tmp_path):
    client = TestClient(create_app(Crashing(), tmp_path / "l.jsonl"), raise_server_exceptions=False)
    r = client.post("/extract", json={"narrative": "boom"})
    assert r.status_code == 500
    body = r.json()
    assert body["error"] == "internal server error" and body["request_id"]
    assert "secret internal stack detail" not in r.text
